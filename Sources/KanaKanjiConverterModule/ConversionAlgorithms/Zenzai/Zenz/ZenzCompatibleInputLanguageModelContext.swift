#if Zenzai || ZenzaiCPU
import llama
#endif

import EfficientNGram
import Foundation

/// typo correction から見た入力言語モデルの共通インターフェース。
/// 文字列の token 化、語彙の参照、次 token の対数確率分布の取得だけを抽象化する。
protocol ZenzCompatibleInputLanguageModelContext {
    var vocabSize: Int { get }
    func encodeRaw(_ text: String) -> [Int]
    func tokenToSingleCharacter(tokenID: Int) -> Character?
    func nextLogProbs(promptTokenIDs: [Int], emittedTokenIDs: [Int]) -> [Float]?
    /// `emittedTokenIDBatch`の列ごとに、次tokenの対数確率分布をまとめて求める。値は1つずつ求めたときとまったく同じになる。求められなかった列はnil
    func nextLogProbs(promptTokenIDs: [Int], emittedTokenIDBatch: [[Int]]) -> [[Float]?]
    /// 1回の`nextLogProbs(promptTokenIDs:emittedTokenIDBatch:)`に渡す列の数の上限。1なら、まとめても速くならないか、値が変わりうるので、先回りして求めない
    var maximumBatchCount: Int { get }
    var finiteHistoryCacheDescriptor: ZenzFiniteHistoryCacheDescriptor? { get }
}

struct ZenzFiniteHistoryCacheDescriptor {
    var namespace: String
    var tokenLimit: Int
}

extension ZenzCompatibleInputLanguageModelContext {
    var finiteHistoryCacheDescriptor: ZenzFiniteHistoryCacheDescriptor? { nil }

    var maximumBatchCount: Int { 1 }

    func nextLogProbs(promptTokenIDs: [Int], emittedTokenIDBatch: [[Int]]) -> [[Float]?] {
        emittedTokenIDBatch.map { self.nextLogProbs(promptTokenIDs: promptTokenIDs, emittedTokenIDs: $0) }
    }
}

struct NGramContext: ZenzCompatibleInputLanguageModelContext {
    private let model: EfficientNGram
    private let tokenizer: ZenzTokenizer

    init(
        model: EfficientNGram,
        cacheNamespace: String,
        historyTokenLimit: Int,
        tokenizer: ZenzTokenizer = .init()
    ) {
        self.model = model
        self.cacheNamespace = cacheNamespace
        self.historyTokenLimit = historyTokenLimit
        self.tokenizer = tokenizer
    }

    private let cacheNamespace: String
    private let historyTokenLimit: Int

    var vocabSize: Int {
        self.tokenizer.vocabSize
    }

    var finiteHistoryCacheDescriptor: ZenzFiniteHistoryCacheDescriptor? {
        .init(namespace: self.cacheNamespace, tokenLimit: self.historyTokenLimit)
    }

    func encodeRaw(_ text: String) -> [Int] {
        self.tokenizer.encode(text: text)
    }

    func tokenToSingleCharacter(tokenID: Int) -> Character? {
        let text = self.tokenizer.decode(tokens: [tokenID])
        guard text.count == 1 else {
            return nil
        }
        return text.first
    }

    func nextLogProbs(promptTokenIDs: [Int], emittedTokenIDs: [Int]) -> [Float]? {
        let probs = self.model.bulkPredict(promptTokenIDs + emittedTokenIDs)
        guard probs.count == self.vocabSize else {
            return nil
        }
        return Self.normalizeLogProbs(probs.map { logf(max(Float($0), 1e-20)) })
    }

    private static func normalizeLogProbs(_ values: [Float]) -> [Float] {
        guard let maxLogProb = values.max() else {
            return values
        }
        var normalized = values
        var sumExp: Float = 0
        for value in normalized {
            sumExp += expf(value - maxLogProb)
        }
        let logSumExp = maxLogProb + logf(sumExp)
        for index in normalized.indices {
            normalized[index] -= logSumExp
        }
        return normalized
    }
}

extension ZenzContext: ZenzCompatibleInputLanguageModelContext {
    func encodeRaw(_ text: String) -> [Int] {
        self.encodeRaw(text, addBOS: false, addEOS: false).map(Int.init)
    }

    func tokenToSingleCharacter(tokenID: Int) -> Character? {
        let piece = self.tokenToPiece(token: llama_token(tokenID))
        let data = Data(piece.map { UInt8(bitPattern: $0) })
        guard let text = String(data: data, encoding: .utf8), text.count == 1 else {
            return nil
        }
        return text.first
    }

    func nextLogProbs(promptTokenIDs: [Int], emittedTokenIDs: [Int]) -> [Float]? {
        if self.maximumBatchCount > 1 {
            return self.nextLogProbs(promptTokenIDs: promptTokenIDs, emittedTokenIDBatch: [emittedTokenIDs])[0]
        }
        return self.sequentialNextLogProbs(promptTokenIDs: promptTokenIDs, emittedTokenIDs: emittedTokenIDs)
    }

    var maximumBatchCount: Int {
        #if canImport(Darwin)
        // GPU(Metal)の行列の積は，1 回に評価するトークンの数で計算の経路が変わり，値の最後の桁が変わりうる。まとめない
        1
        #else
        // CPU の推論は，まとめても 1 つずつ評価したときと同じ値になる(ZenzSequenceTree)
        8
        #endif
    }

    func nextLogProbs(promptTokenIDs: [Int], emittedTokenIDBatch: [[Int]]) -> [[Float]?] {
        guard self.maximumBatchCount > 1 else {
            return emittedTokenIDBatch.map { self.sequentialNextLogProbs(promptTokenIDs: promptTokenIDs, emittedTokenIDs: $0) }
        }
        return self.branchingLogits(promptTokens: promptTokenIDs, paths: emittedTokenIDBatch.map { promptTokenIDs + $0 }) { logits in
            self.logProbabilities(of: logits)
        } ?? emittedTokenIDBatch.map { self.sequentialNextLogProbs(promptTokenIDs: promptTokenIDs, emittedTokenIDs: $0) }
    }

    /// 1 本の系列(入力予測の系列)を使い回して求める
    private func sequentialNextLogProbs(promptTokenIDs: [Int], emittedTokenIDs: [Int]) -> [Float]? {
        let fullTokenIDs = (promptTokenIDs + emittedTokenIDs).map { llama_token($0) }
        guard !fullTokenIDs.isEmpty else {
            return nil
        }
        let startOffset = fullTokenIDs.count - 1
        guard let logits = self.inputPredictionLogits(tokens: fullTokenIDs, startOffset: startOffset) else {
            return nil
        }
        return self.logProbabilities(of: logits)
    }

    private func logProbabilities(of logits: UnsafeMutablePointer<Float>) -> [Float] {
        var logitValues: [Float] = Array(repeating: 0, count: self.vocabSize)
        var maxLogit: Float = -.infinity
        for index in logitValues.indices {
            let value = logits[index]
            logitValues[index] = value
            if value > maxLogit {
                maxLogit = value
            }
        }
        var sumExp: Float = 0
        for value in logitValues {
            sumExp += expf(value - maxLogit)
        }
        let logSumExp = maxLogit + logf(sumExp)
        for index in logitValues.indices {
            logitValues[index] -= logSumExp
        }
        return logitValues
    }
}
