import EfficientNGram
package import Foundation
import SwiftUtils

/// 同一モデルのnative contextをConverter間で共有する。
///
/// CPU推論を直列化することで、複数Converterが同時に18 MiBのKV cacheを保持する
/// ことを避ける。context内のKV再利用は毎回完全なtoken prefixを照合するため、
/// セッションを跨いでも推論結果には影響しない。
private final class SharedZenzCache: @unchecked Sendable {
    static let shared = SharedZenzCache()

    private init() {
        self.cache.countLimit = 1
    }

    func zenz(resourceURL: URL) throws -> Zenz {
        try self.lock.withLock {
            let key = resourceURL.absoluteString as NSString
            if let cached = self.cache.object(forKey: key) {
                return cached
            }
            let zenz = try Zenz(resourceURL: resourceURL)
            self.cache.setObject(zenz, forKey: key)
            return zenz
        }
    }

    private let cache = NSCache<NSString, Zenz>()
    private let lock = NSLock()
}

package final class Zenz {
    package var resourceURL: URL
    private var zenzContext: ZenzContext?
    private let turns = ZenzInferenceTurns()

    package static func shared(resourceURL: URL) throws -> Zenz {
        try SharedZenzCache.shared.zenz(resourceURL: resourceURL)
    }

    init(resourceURL: URL) throws {
        self.resourceURL = resourceURL
        do {
            #if canImport(Darwin)
            if #available(iOS 16, macOS 13, *) {
                self.zenzContext = try ZenzContext.createContext(path: resourceURL.path(percentEncoded: false))
            } else {
                // this is not percent-encoded
                self.zenzContext = try ZenzContext.createContext(path: resourceURL.path)
            }
            #else
            // this is not percent-encoded
            self.zenzContext = try ZenzContext.createContext(path: resourceURL.path)
            #endif
            debug("Loaded model \(resourceURL.lastPathComponent)")
        } catch {
            throw error
        }
    }

    package func endSession() {
        // contextはモデル単位で共有される。各呼び出し時にtoken prefixを照合して
        // 不一致範囲を除去するため、Converter単位のnative context再生成は不要。
    }

    func candidateEvaluate(
        convertTarget: String,
        convertTargetCursorPosition: Int? = nil,
        candidates: [Candidate],
        requestRichCandidates: Bool,
        prefixConstraint: Kana2Kanji.PrefixConstraint,
        personalizationMode: (mode: ConvertRequestOptions.ZenzaiMode.PersonalizationMode, base: EfficientNGram, personal: EfficientNGram)?,
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode,
        memoizationCache: ZenzaiMemoizationCache
    ) -> CandidateEvaluationResult {
        self.turns.withTurn {
            guard let zenzContext else {
                return .error
            }
            zenzContext.interruptionSlot.set(memoizationCache.interruption)
            defer {
                zenzContext.interruptionSlot.set(nil)
                // 途中でやめた評価を，次の評価の続きとして使わない
                if memoizationCache.interruption?.wasInterrupted == true {
                    zenzContext.setPreviousEvaluationPrompt("")
                }
            }
            for candidate in candidates {
                return ZenzCandidateEvaluator.evaluate(
                    context: zenzContext,
                    input: convertTarget.toKatakana(),
                    inputCursorPosition: convertTargetCursorPosition,
                    candidate: candidate,
                    requestRichCandidates: requestRichCandidates,
                    prefixConstraint: prefixConstraint,
                    personalizationMode: personalizationMode,
                    versionDependentConfig: versionDependentConfig,
                    memoizationCache: memoizationCache
                )
            }
            return .error
        }
    }

    /// 左の文脈(プロンプトの先頭)を前もって KV に置く。次の変換は，置いた分を計算し直さずに使う。結果は変わらない
    func preloadLeftContext(
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode,
        interruption: InferenceInterruption? = nil,
        shouldStop: () -> Bool = { false }
    ) {
        self.turns.withTurn {
            guard let zenzContext else {
                return
            }
            guard let prefix = ZenzCandidateEvaluator.leftContextPromptPrefix(versionDependentConfig: versionDependentConfig) else {
                return
            }
            zenzContext.interruptionSlot.set(interruption)
            defer { zenzContext.interruptionSlot.set(nil) }
            zenzContext.preloadPrefix(zenzContext.encode(zenzContext.normalizeForModel(prefix), addBOS: true, addEOS: false), shouldStop: shouldStop)
        }
    }

    /// 読みと文脈のもとで，与えた表記ごとの log P(表記 | 読み, 文脈) を，検証木で 1 回の推論にまとめて求める。
    /// 木に入りきらなかった表記と，推論に失敗したときは nil
    func scoreCandidates(
        convertTarget: String,
        texts: [String],
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode,
        maximumTreeTokens: Int,
        maximumCandidates: Int,
        interruption: InferenceInterruption? = nil
    ) -> (scores: [Float?], evaluatedTokens: Int, decodedPromptTokens: Int) {
        self.turns.withTurn {
            guard let zenzContext else {
                return (texts.map { _ in nil }, 0, 0)
            }
            zenzContext.interruptionSlot.set(interruption)
            defer { zenzContext.interruptionSlot.set(nil) }
            return ZenzCandidateEvaluator.scoreCandidates(
                context: zenzContext,
                input: convertTarget.toKatakana(),
                texts: texts,
                versionDependentConfig: versionDependentConfig,
                maximumTreeTokens: maximumTreeTokens,
                maximumCandidates: maximumCandidates
            )
        }
    }

    func predictNextInputText(
        leftSideContext: String,
        composingText: String,
        count: Int,
        minLength: Int = 1,
        maxEntropy: Float?,
        versionDependentConfig: ConvertRequestOptions.ZenzaiVersionDependentMode,
        possibleNexts: [String] = []
    ) -> String {
        self.turns.withTurn {
            guard let zenzContext else {
                return ""
            }
            return ZenzInputTextGenerator.generate(
                context: zenzContext,
                leftSideContext: leftSideContext,
                composingText: composingText,
                count: count,
                minLength: minLength,
                maxEntropy: maxEntropy,
                versionDependentConfig: versionDependentConfig,
                possibleNexts: possibleNexts
            )
        }
    }

    package func pureGreedyDecoding(pureInput: String, maxCount: Int = .max) -> String {
        self.turns.withTurn {
            guard let zenzContext else {
                return ""
            }
            return ZenzPureGreedyDecoder.decode(
                context: zenzContext,
                leftSideContext: pureInput,
                maxCount: maxCount
            )
        }
    }

    func scoreTypoInputs(
        leftSideContext: String,
        inputs: [ComposingText],
        inputStyle: InputStyle,
        cache: ZenzaiTypoGenerationCache,
        shouldStop: () -> Bool
    ) -> [Float?] {
        self.turns.withYieldingTurn(shouldStop: shouldStop) { shouldStop in
            guard let zenzContext else {
                return inputs.map { _ in nil }
            }
            return ZenzaiTypoCandidateGenerator.scoreInputs(
                context: zenzContext,
                leftSideContext: leftSideContext,
                inputs: inputs,
                inputStyle: inputStyle,
                cache: cache,
                shouldStop: shouldStop
            )
        }
    }

    func generateTypoCandidates(
        leftSideContext: String,
        composingText: ComposingText,
        inputStyle: InputStyle,
        experimentalConfig: ExperimentalTypoCorrectionConfig,
        cache: ZenzaiTypoGenerationCache,
        shouldStop: () -> Bool
    ) -> [ZenzaiTypoCandidate] {
        self.turns.withYieldingTurn(shouldStop: shouldStop) { shouldStop in
            guard let zenzContext else {
                return []
            }
            return ZenzaiTypoCandidateGenerator.generate(
                context: zenzContext,
                leftSideContext: leftSideContext,
                composingText: composingText,
                inputStyle: inputStyle,
                experimentalConfig: experimentalConfig,
                cache: cache,
                shouldStop: shouldStop
            )
        }
    }
}

/// 1 つの native context を使う順番。
///
/// 打ち間違いの訂正の探索は長い(1 回で数秒になることがある)ので，変換や候補の採点が待っていたら，探索の区切りで順番を譲り，済んだら続ける。
final class ZenzInferenceTurns: @unchecked Sendable {
    private let condition = NSCondition()
    private var isHeld = false
    /// 順番を待っている，待たせたくない呼び出しの数
    private var waitingCount = 0

    /// 変換や採点の推論。譲れる推論が動いていれば，譲ってもらう
    func withTurn<T>(_ body: () -> T) -> T {
        self.condition.lock()
        self.waitingCount += 1
        while self.isHeld {
            self.condition.wait()
        }
        self.waitingCount -= 1
        self.isHeld = true
        self.condition.unlock()
        defer { self.release() }
        return body()
    }

    /// 譲れる推論。body が区切りごとに shouldStop を呼ぶので，そのとき待っている呼び出しがあれば，順番を譲り，戻ってきたら続ける。
    /// context は呼び出しのたびに token prefix を照合するので，あいだにほかの推論が入っても，続きの結果は変わらない
    func withYieldingTurn<T>(shouldStop: () -> Bool, _ body: (_ shouldStop: () -> Bool) -> T) -> T {
        self.takeYieldingTurn()
        defer { self.release() }
        return withoutActuallyEscaping(shouldStop) { isCancelled in
            body {
                if isCancelled() {
                    return true
                }
                if self.hasWaiting {
                    self.release()
                    self.takeYieldingTurn()
                }
                return isCancelled()
            }
        }
    }

    /// 待たせたくない呼び出しがすべて済んでから，順番を取る
    private func takeYieldingTurn() {
        self.condition.lock()
        while self.isHeld || self.waitingCount > 0 {
            self.condition.wait()
        }
        self.isHeld = true
        self.condition.unlock()
    }

    private var hasWaiting: Bool {
        self.condition.lock()
        defer { self.condition.unlock() }
        return self.waitingCount > 0
    }

    private func release() {
        self.condition.lock()
        self.isHeld = false
        self.condition.broadcast()
        self.condition.unlock()
    }
}
