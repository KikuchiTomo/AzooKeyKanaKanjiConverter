#if Zenzai || ZenzaiCPU
import llama
#endif
public import Foundation
import SwiftUtils

/// jinen(読みと左文脈から表記を出すかな漢字変換の言語モデル．Qwen3 系の GGUF)で変換し，与えた表記を採点する。
///
/// プロンプトは「[U+EE02 左文脈] U+EE00 読み(カタカナ) U+EE01」を NFKC にしたもの。出力は NFKC の表記。
/// 変換は 1 トークンずつ進められる(beginConversion と advance)。呼び出し側が打鍵の合間に少しずつ進めるため。
/// KV に置いたトークンを覚えておき，次の呼び出しでは共通の先頭を使い回す。ほかの呼び出しが挟まっても，足りない分を評価し直す。
/// 変換の出力の見込み(ほかのモデルの変換など)を渡すと，見込みのトークンをまとめて評価し，貪欲法の出力と合っていた所まで一度に進む。
/// 合っていたかは 1 トークンずつ確かめるので，出力は見込みによらず同じになる。
/// 1 つのインスタンスは 1 つのスレッドから使う。
/// - Warning: このAPIは experimental であり、予告なく変更または削除される可能性があります。
public final class ExperimentalJinen {
    public struct Conversion: Sendable, Equatable {
        /// 出力の表記(NFKC)
        public var text: String
        /// log P(表記, 出力の終わり | 読み, 文脈)
        public var logProbability: Float
    }

    /// 途中まで進めた変換
    public struct ConversionProgress: Sendable {
        public enum State: Sendable, Equatable {
            case running
            /// 出し終えた。出力が空だったか，トークンの数の上限までに終わらなかったときは nil
            case finished(Conversion?)
            /// 推論に失敗した
            case failed
        }

        public fileprivate(set) var state: State = .running
        fileprivate var tokens: [Int32]
        /// プロンプトのトークンの数
        fileprivate let promptCount: Int
        /// 出力の見込みのトークン。無ければ空
        fileprivate let draft: [Int32]
        /// 見込みの中で，次に出ると見る位置。合わなければ探し直す。見つからなければ nil
        fileprivate var draftPosition: Int?
        fileprivate var output: [UInt8] = []
        fileprivate var logProbability: Float = 0
        fileprivate var remaining: Int

        /// 出したトークンに合わせて，次に出ると見る見込みの位置を進める。外れていたら，見込みの残りから同じトークンを探して戻る
        fileprivate mutating func followDraft(_ token: Int32) {
            let expected = self.draftPosition ?? self.searchStart
            if self.draftPosition != nil, expected < self.draft.count, self.draft[expected] == token {
                self.draftPosition = expected + 1
                return
            }
            if self.draftPosition != nil {
                self.searchStart = expected
            }
            self.draftPosition = self.draft.indices.dropFirst(self.searchStart).first { self.draft[$0] == token }.map { $0 + 1 }
        }

        /// 見込みから外れたときに，戻る位置を探し始める所
        fileprivate var searchStart = 0
    }

    #if Zenzai || ZenzaiCPU
    private let model: OpaquePointer
    private let vocab: OpaquePointer
    private let context: OpaquePointer
    private var batch: llama_batch
    /// KV に置いたトークン(位置 0 から)
    private var placed: [llama_token] = []
    /// 今のプロンプトで，もう求めた log P(表記のトークン, 出力の終わり | プロンプト)
    private var knownScores: (prompt: [llama_token], scores: [[llama_token]: Float]) = ([], [:])
    /// KV に置いたトークンごとの対数確率(前のトークンまでを条件にしたもの)。求めていない位置は nil
    private var placedLogProbabilities: [Float?] = []
    private let vocabularySize: Int
    private let endOfOutput: llama_token
    private static let contextLength: Int32 = 512
    private static let ubatchSize = 64
    /// プロンプトの残りがこれより多ければ，プロンプトの評価だけで 1 歩にする
    private static let promptTokensPerMixedStep = 4
    /// 見込みから外れたあと，見込みの続きに戻ったときに 1 回に確かめるトークンの数
    private static let rejoinedDraftTokens = 8

    /// GGUF を読む。読めなければ投げる
    public init(modelURL: URL) throws {
        ZenzBackend.initializeIfNeeded()
        var modelParams = llama_model_default_params()
        modelParams.use_mmap = true
        #if ZenzaiCPU
        modelParams.n_gpu_layers = 0
        #endif
        guard let model = llama_model_load_from_file(modelURL.path, modelParams) else {
            throw ZenzError.couldNotLoadModel(path: modelURL.path)
        }
        guard let vocab = llama_model_get_vocab(model) else {
            llama_model_free(model)
            throw ZenzError.couldNotLoadVocab
        }
        var params = llama_context_default_params()
        params.n_ctx = UInt32(Self.contextLength)
        params.n_batch = UInt32(Self.contextLength)
        params.n_ubatch = UInt32(Self.ubatchSize)
        params.n_seq_max = 1
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
        params.n_threads = Int32(ZenzContext.inferenceThreadCount)
        params.n_threads_batch = Int32(ZenzContext.inferenceThreadCount)
        params.no_perf = true
        #if ZenzaiCPU
        params.offload_kqv = false
        #endif
        guard let context = llama_init_from_model(model, params) else {
            llama_model_free(model)
            throw ZenzError.couldNotLoadContext
        }
        self.model = model
        self.vocab = vocab
        self.context = context
        self.batch = llama_batch_init(Self.contextLength, 0, 1)
        self.vocabularySize = Int(llama_vocab_n_tokens(vocab))
        self.endOfOutput = llama_vocab_eos(vocab)
    }

    deinit {
        llama_batch_free(self.batch)
        llama_free(self.context)
        llama_model_free(self.model)
    }

    /// 左の文脈(プロンプトの先頭)を KV に前もって置く。次の変換は，置いた分を計算し直さずに使う。結果は変わらない。
    ///
    /// 置くのは物理バッチ(n_ubatch)いっぱいの数ずつに区切った分だけで，区切りの位置は「前に置いたものと共通の先頭の長さ」から数える。
    /// あとの変換が置くはずだった区切りと同じ区切りで置くので，KV がビット単位で同じになる(いっぱいの区切りと途中までの区切りでは，値の最後の桁が変わりうる)
    public func preload(leftContext: String, maximumLeftContextLength: Int = 40, shouldStop: () -> Bool = { false }) {
        let context = String(leftContext.suffix(maximumLeftContextLength))
        guard !context.isEmpty else {
            return
        }
        let tokens = self.tokenize(("\u{EE02}" + context).precomposedStringWithCompatibilityMapping, addSpecial: true)
        let start = self.placed.commonPrefix(with: tokens).count
        let end = start + (tokens.count - start) / Self.ubatchSize * Self.ubatchSize
        guard end > start, end <= Int(Self.contextLength) else {
            return
        }
        // 物理バッチ 1 つ分ずつ置き，区切りの境目で止める(キーが来たら譲る)
        var position = start
        while position < end {
            if position > start, shouldStop() {
                return
            }
            position += Self.ubatchSize
            guard self.place(Array(tokens.prefix(position))) else {
                return
            }
        }
    }

    /// 読み(ひらがな)を貪欲法で変換し始める。プロンプトを作れないときは nil
    /// - Parameter draft: 出力の見込みの表記。渡すと推論の回数が減る(出力は変わらない)
    public func beginConversion(reading: String, leftContext: String, maximumLeftContextLength: Int = 40, draft: String? = nil) -> ConversionProgress? {
        guard !reading.isEmpty, let (prompt, promptText) = self.prompt(reading: reading, leftContext: leftContext, maximumLeftContextLength: maximumLeftContextLength) else {
            return nil
        }
        let remaining = reading.count * 2 + 8
        let draftTokens = draft.map { self.tokens(of: $0.precomposedStringWithCompatibilityMapping, after: prompt, promptText: promptText) } ?? []
        // 長すぎる見込みは使わない(KV に入らず，出力の上限も超える)
        let usable = draftTokens.count <= remaining && prompt.count + draftTokens.count < Int(Self.contextLength)
        return ConversionProgress(tokens: prompt, promptCount: prompt.count, draft: usable ? draftTokens : [], draftPosition: 0, remaining: remaining)
    }

    /// 読みを打っているあいだに，プロンプトの先頭のうち読みが延びても変わらない部分を KV に置いておく。変換の結果は変わらない
    public func preparePrompt(reading: String, leftContext: String, maximumLeftContextLength: Int = 40) {
        guard !reading.isEmpty, let (prompt, _) = self.prompt(reading: reading, leftContext: leftContext, maximumLeftContextLength: maximumLeftContextLength) else {
            return
        }
        // 最後の 1 つは読みの終わりの印なので置かない
        _ = self.place(Array(prompt.dropLast()))
    }

    /// 変換を 1 歩進める(推論 1 回)。見込みと合っているあいだは何トークンも進む。出し終えたら progress.state が finished になる
    public func advance(_ progress: inout ConversionProgress) {
        guard progress.state == .running else {
            return
        }
        guard progress.remaining > 0 else {
            progress.state = .finished(nil)
            return
        }
        // プロンプトの評価が多く残っていれば，それだけで 1 歩にする(1 歩を短くするため)
        let head = Array(progress.tokens.dropLast())
        if head.count - self.placed.commonPrefix(with: head).count > Self.promptTokensPerMixedStep {
            if !self.place(head) {
                progress.state = .failed
            }
            return
        }
        let guess = self.guess(for: progress)
        guard let last = progress.tokens.last, progress.tokens.count + guess.count < Int(Self.contextLength), self.place(head),
              self.decode([last] + guess, from: head.count, allOutputs: true) else {
            progress.state = .failed
            return
        }
        let prompt = Array(progress.tokens.prefix(progress.promptCount))
        if progress.tokens.count == progress.promptCount, !guess.isEmpty, guess == progress.draft {
            // 見込みの表記の点数も，この 1 回の推論から分かる
            if let score = self.sumOfLogProbabilities(of: guess + [self.endOfOutput], at: 0) {
                self.remember(score, of: guess, after: prompt)
            }
        }
        for index in 0 ... guess.count {
            guard index == 0 || progress.remaining > 0 else {
                progress.state = .finished(nil)
                return
            }
            progress.remaining -= 1
            guard let row = llama_get_logits_ith(self.context, Int32(index)) else {
                progress.state = .failed
                return
            }
            let normalizer = ZenzLogSumExp.compute(row, count: self.vocabularySize)
            var best = 0
            for candidate in 1 ..< self.vocabularySize where row[candidate] > row[best] {
                best = candidate
            }
            progress.logProbability += row[best] - normalizer
            if llama_vocab_is_eog(self.vocab, llama_token(best)) {
                if llama_token(best) == self.endOfOutput {
                    self.remember(progress.logProbability, of: Array(progress.tokens.dropFirst(progress.promptCount)), after: prompt)
                }
                let text = String(decoding: progress.output, as: UTF8.self)
                progress.state = .finished(text.isEmpty ? nil : Conversion(text: text, logProbability: progress.logProbability))
                return
            }
            progress.output += self.piece(llama_token(best))
            progress.tokens.append(llama_token(best))
            progress.followDraft(llama_token(best))
            guard index < guess.count, guess[index] == llama_token(best) else {
                return
            }
        }
    }

    /// 次に出ると見るトークンの並び
    private func guess(for progress: ConversionProgress) -> [llama_token] {
        guard let position = progress.draftPosition, position < progress.draft.count else {
            return []
        }
        // 外れたあとに見込みへ戻ったときは，また外れることがあるので少しずつ確かめる
        let generated = progress.tokens.count - progress.promptCount
        let limit = generated == 0 ? progress.draft.count : Self.rejoinedDraftTokens
        return Array(progress.draft[position...].prefix(limit))
    }

    /// 読み(ひらがな)を貪欲法で変換する。推論に失敗したとき，トークンの数の上限までに出力が終わらなかったときは nil
    public func convert(reading: String, leftContext: String, maximumLeftContextLength: Int = 40) -> Conversion? {
        guard var progress = self.beginConversion(reading: reading, leftContext: leftContext, maximumLeftContextLength: maximumLeftContextLength) else {
            return nil
        }
        while progress.state == .running {
            self.advance(&progress)
        }
        if case .finished(let conversion) = progress.state {
            return conversion
        }
        return nil
    }

    /// 表記ごとに log P(表記, 出力の終わり | 読み, 文脈) を求める。表記は NFKC にしてから測る。推論に失敗した表記は nil
    public func score(_ texts: [String], reading: String, leftContext: String, maximumLeftContextLength: Int = 40) -> [Float?] {
        guard !reading.isEmpty, let (prompt, promptText) = self.prompt(reading: reading, leftContext: leftContext, maximumLeftContextLength: maximumLeftContextLength) else {
            return texts.map { _ in nil }
        }
        return texts.map { text in
            let continuation = self.tokens(of: text.precomposedStringWithCompatibilityMapping, after: prompt, promptText: promptText)
            guard !continuation.isEmpty, prompt.count + continuation.count + 1 <= Int(Self.contextLength) else {
                return nil
            }
            if self.knownScores.prompt == prompt, let known = self.knownScores.scores[continuation] {
                return known
            }
            // 前に採点した表記と共通の先頭は，覚えた対数確率を使い，違う所からだけ評価する
            // (共通の最後のトークンは，次のトークンの確率を求めるためにもう一度評価する)
            let sequence = prompt + continuation
            let shared = self.placedLogProbabilities.prefix(self.placed.commonPrefix(with: sequence).count).dropFirst(prompt.count)
            let scored = Array(shared.prefix { $0 != nil }.compactMap { $0 })
            let start = prompt.count - 1 + scored.count
            guard self.place(Array(sequence.prefix(start))), self.decode(Array(sequence[start...]), from: start, allOutputs: true) else {
                return nil
            }
            if let last = scored.last {
                self.placedLogProbabilities[start] = last
            }
            var total = scored.reduce(0, +)
            for (index, target) in (sequence[(start + 1)...] + [self.endOfOutput]).enumerated() {
                guard let row = llama_get_logits_ith(self.context, Int32(index)) else {
                    return nil
                }
                let logProbability = row[Int(target)] - ZenzLogSumExp.compute(row, count: self.vocabularySize)
                total += logProbability
                if start + 1 + index < self.placedLogProbabilities.count {
                    self.placedLogProbabilities[start + 1 + index] = logProbability
                }
            }
            self.remember(total, of: continuation, after: prompt)
            return total
        }
    }

    /// 直前に評価した並びの index 番目からのロジットで，targets の対数確率を足す。ロジットが無ければ nil
    private func sumOfLogProbabilities(of targets: [llama_token], at index: Int) -> Float? {
        var total: Float = 0
        for (offset, target) in targets.enumerated() {
            guard let row = llama_get_logits_ith(self.context, Int32(index + offset)) else {
                return nil
            }
            total += row[Int(target)] - ZenzLogSumExp.compute(row, count: self.vocabularySize)
        }
        return total
    }

    /// 求めた点数を覚える(今のプロンプトのぶんだけ)
    private func remember(_ score: Float, of continuation: [llama_token], after prompt: [llama_token]) {
        if self.knownScores.prompt != prompt {
            self.knownScores = (prompt, [:])
        }
        self.knownScores.scores[continuation] = score
    }

    /// プロンプトのトークンと文字列
    private func prompt(reading: String, leftContext: String, maximumLeftContextLength: Int) -> ([llama_token], String)? {
        let context = String(leftContext.suffix(maximumLeftContextLength))
        let text = ((context.isEmpty ? "" : "\u{EE02}" + context) + "\u{EE00}" + reading.toKatakana() + "\u{EE01}").precomposedStringWithCompatibilityMapping
        let prompt = self.tokenize(text, addSpecial: true)
        guard prompt.count >= 2, prompt.count + 1 < Int(Self.contextLength) else {
            return nil
        }
        return (prompt, text)
    }

    /// KV がちょうど tokens になるようにする(共通の先頭は残し，違う部分を消して評価し直す)
    private func place(_ tokens: [llama_token]) -> Bool {
        let common = self.placed.commonPrefix(with: tokens).count
        llama_memory_seq_rm(llama_get_memory(self.context), 0, llama_pos(common), -1)
        self.placed = Array(tokens.prefix(common))
        self.placedLogProbabilities = Array(self.placedLogProbabilities.prefix(common))
        guard common < tokens.count else {
            return true
        }
        return self.decode(Array(tokens[common...]), from: common, allOutputs: false, logitsForLast: false)
    }

    /// トークンを position から並べて評価し，KV に置いたトークンを覚える。allOutputs ならすべてのトークンの，そうでなければ最後のトークンのロジットを出す
    private func decode(_ tokens: [llama_token], from position: Int, allOutputs: Bool, logitsForLast: Bool = true) -> Bool {
        guard !tokens.isEmpty, position == self.placed.count, position + tokens.count <= Int(Self.contextLength) else {
            return false
        }
        self.batch.n_tokens = 0
        for (index, token) in tokens.enumerated() {
            let slot = Int(self.batch.n_tokens)
            self.batch.token[slot] = token
            self.batch.pos[slot] = llama_pos(position + index)
            self.batch.n_seq_id[slot] = 1
            self.batch.seq_id[slot]![0] = 0
            self.batch.logits[slot] = (allOutputs || (logitsForLast && index == tokens.count - 1)) ? 1 : 0
            self.batch.n_tokens += 1
        }
        guard llama_decode(self.context, self.batch) == 0 else {
            // 途中まで置いたかわからないので，KV を空にする
            llama_memory_seq_rm(llama_get_memory(self.context), 0, 0, -1)
            self.placed = []
            self.placedLogProbabilities = []
            return false
        }
        self.placed += tokens
        self.placedLogProbabilities += Array(repeating: nil, count: tokens.count)
        return true
    }

    /// prompt に続く text のトークン。続けて分けたものの先頭が prompt と一致しなければ，text だけを分ける
    private func tokens(of text: String, after prompt: [llama_token], promptText: String) -> [llama_token] {
        let joined = self.tokenize(promptText + text, addSpecial: true)
        if joined.count > prompt.count, Array(joined.prefix(prompt.count)) == prompt {
            return Array(joined.dropFirst(prompt.count))
        }
        return self.tokenize(text, addSpecial: false)
    }

    private func tokenize(_ text: String, addSpecial: Bool) -> [llama_token] {
        let capacity = text.utf8.count + 8
        var tokens = [llama_token](repeating: 0, count: capacity)
        let count = llama_tokenize(self.vocab, text, Int32(text.utf8.count), &tokens, Int32(capacity), addSpecial, true)
        return count > 0 ? Array(tokens.prefix(Int(count))) : []
    }

    private func piece(_ token: llama_token) -> [UInt8] {
        var buffer = [CChar](repeating: 0, count: 64)
        let count = llama_token_to_piece(self.vocab, token, &buffer, Int32(buffer.count), 0, false)
        return count > 0 ? buffer.prefix(Int(count)).map { UInt8(bitPattern: $0) } : []
    }
    #else
    /// Zenzai の trait が無いビルドでは使えない
    public init(modelURL: URL) throws {
        throw ZenzError.couldNotLoadModel(path: modelURL.path)
    }

    public func beginConversion(reading: String, leftContext: String, maximumLeftContextLength: Int = 40, draft: String? = nil) -> ConversionProgress? {
        nil
    }

    public func preparePrompt(reading: String, leftContext: String, maximumLeftContextLength: Int = 40) {}

    public func advance(_ progress: inout ConversionProgress) {
        progress.state = .failed
    }

    public func convert(reading: String, leftContext: String, maximumLeftContextLength: Int = 40) -> Conversion? {
        nil
    }

    public func score(_ texts: [String], reading: String, leftContext: String, maximumLeftContextLength: Int = 40) -> [Float?] {
        texts.map { _ in nil }
    }
    #endif
}
