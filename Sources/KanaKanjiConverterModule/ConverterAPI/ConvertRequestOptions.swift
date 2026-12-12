//
//  ConvertRequestOptions.swift
//  Keyboard
//
//  Created by ensan on 2022/12/20.
//  Copyright © 2022 ensan. All rights reserved.
//

public import Foundation

public struct ConvertRequestOptions: Sendable {
    /// 文全体の候補の文字列に，外の言語モデルの点数(対数．高いほどよい)を付ける．nil なら使わない．
    /// Zenzai を使わない変換で，辞書のコストの上位 candidateRescoreCount 件にこの点数を足して並べ直す
    public var candidateRescorer: (@Sendable ([String]) -> [Float])?
    public var candidateRescoreCount: Int = 64
    /// candidateRescorer と同じ所で，文字列の代わりに候補そのもの(語の並び data，点 value，文節のつながりの点 clauseConnectionValue)と
    /// 読み(変換する文字列の全体)を渡し，候補に足す点を同じ順に受け取る．渡したときは candidateRescorer の代わりに使う
    public var candidateDetailRescorer: (@Sendable (_ candidates: [Candidate], _ reading: String) -> [Float])?
    /// candidateRescorer の点を足して 1 番目になる候補が辞書の 1 語だけのとき，その点の代わりに，辞書の値にこの点(対数．高いほどよい)を足して選び直す．nil なら使わない．
    /// 1 語だけの入力には前後の語が無い．文字の並びの点は「その文字で始まる文」の出やすさなので，送り仮名の無い語(「作」)が送り仮名のある語(「作る」)より必ず高くなる．
    /// そこで，1 語の候補どうしは辞書の値を重く見て比べる．Zenzai を使わない変換にだけ効く．
    /// 経路の点(pathScorer)を足した変換では，singleWordDetector を渡したときだけ働く
    public var singleWordRescorer: (@Sendable ([String]) -> [Float])?
    /// 経路の点(pathScorer)を足した変換で，1 語だけの入力かどうかを決めるのに使う点(経路の点を足さない変換のときの candidateRescorer と同じもの)．
    /// 候補に 1 語のものがあるとき，経路の点なしで求め直した候補にこの点を足し，1 番目が辞書の 1 語なら，singleWordRescorer で選び直した候補を返す
    /// (経路の点を足さない変換と同じ結果になる)．nil なら，経路の点を足した変換では 1 語だけの入力を特別に扱わない
    public var singleWordDetector: (@Sendable ([String]) -> [Float])?
    /// ラティスの N-best で，同じ表記になる経路(語の区切りや品詞だけが違う経路)を点の高い 1 本にまとめる．
    /// N_best を増やさずに，文全体の候補の種類が増える．Zenzai を使わない変換にだけ効く
    public var mergesSameSurfacePaths: Bool = false
    /// ラティスの探索の中で，経路の表記(文字の並び)に外の言語モデルの点を足す．nil なら使わない．Zenzai を使わない変換にだけ効く．
    /// 同じセッションの中では同じ設定で呼ぶこと(前の変換のラティスを使い回すので，途中で変えると点が混ざる)
    public var pathScorer: PathScorer?

    public struct PathScorer: Sendable {
        /// 経路(histories)のそれぞれに語(word)を足したときの点(対数．高いほどよい)を，同じ順に返す．文末では word に nil を渡す
        public var score: @Sendable (_ histories: [PathHistory], _ word: String?) -> [Float]

        /// 読み(reading．変換する文字列の全体)の range の位置にある語(word)の点(対数．高いほどよい)．経路には依らない．nil なら足さない．
        /// 前の変換のラティスを使い回すとき，変わらなかった部分のノードの点は計算し直さない(後ろの読みが変わっても前の点のまま)
        public var wordScore: (@Sendable (_ word: String, _ reading: [Character], _ range: Range<Int>, _ lcid: Int) -> Float)?

        public init(
            score: @escaping @Sendable (_ histories: [PathHistory], _ word: String?) -> [Float],
            wordScore: (@Sendable (_ word: String, _ reading: [Character], _ range: Range<Int>, _ lcid: Int) -> Float)? = nil
        ) {
            self.score = score
            self.wordScore = wordScore
        }
    }

    /// 経路の表記の終わりの文字(capacity 字まで)を，2 つの整数に詰めたもの．文字ごとに 21 ビット(値 + 1．0 は空き)
    public struct PathHistory: Hashable, Sendable {
        public static let capacity = 6
        private static let slotBits: UInt64 = 21
        private static let slotMask: UInt64 = (1 << 21) - 1
        private static let wordMask: UInt64 = (1 << 63) - 1
        /// 古い方の 3 字と，新しい方の 3 字
        public private(set) var older: UInt64 = 0
        public private(set) var newer: UInt64 = 0

        public init() {}

        public mutating func append(_ scalar: Unicode.Scalar) {
            older = ((older << Self.slotBits) | (newer >> (Self.slotBits * 2))) & Self.wordMask
            newer = ((newer << Self.slotBits) | UInt64(scalar.value + 1)) & Self.wordMask
        }

        public func appending(_ word: String) -> PathHistory {
            var result = self
            for scalar in word.unicodeScalars {
                result.append(scalar)
            }
            return result
        }

        /// 新しい方から index 番目(0 が最後の文字)．空きなら nil
        public func scalar(fromEnd index: Int) -> Unicode.Scalar? {
            guard index >= 0, index < Self.capacity else {
                return nil
            }
            let half = Self.capacity / 2
            let value = index < half ? (newer >> (Self.slotBits * UInt64(index))) & Self.slotMask : (older >> (Self.slotBits * UInt64(index - half))) & Self.slotMask
            return value == 0 ? nil : Unicode.Scalar(UInt32(value - 1))
        }

        /// 入っている文字の数．capacity より少なければ，経路の表記の全部が入っている
        public var count: Int {
            var result = 0
            while result < Self.capacity, scalar(fromEnd: result) != nil {
                result += 1
            }
            return result
        }

        /// 終わりの limit 字まで(古い順)
        public func suffix(_ limit: Int) -> [Unicode.Scalar] {
            var result: [Unicode.Scalar] = []
            var index = min(limit, Self.capacity) - 1
            while index >= 0 {
                if let scalar = scalar(fromEnd: index) {
                    result.append(scalar)
                }
                index -= 1
            }
            return result
        }
    }

    public enum PredictionMode: Sendable, Equatable {
        case autoMix
        case manualMix
        case disabled

        var isEnabled: Bool {
            self != .disabled
        }

        var shouldMix: Bool {
            self == .autoMix
        }
    }

    /// 通常の変換リクエストで classic typo correction をどう扱うかの設定。
    public enum TypoCorrectionMode: Sendable, Equatable, Hashable {
        /// プラットフォーム既定に従います。
        case automatic
        /// classic typo correction を常に有効にします。
        case enabled
        /// typo correction を無効にします。
        case disabled
    }
    /// 変換リクエストに必要な設定データ
    ///
    /// - parameters:
    ///   - N_best: 変換候補の数。上位`N`件までの言語モデル上の妥当性を保証します。大きくすると計算量が増加します。
    ///   - requireJapanesePrediction: 日本語の予測変換候補の扱い。`.autoMix`は候補に混ぜ、`.manualMix`は`ConversionResult`に分離、`.disabled`は生成しません。
    ///   - requireEnglishPrediction: 英語の予測変換候補の扱い。`.autoMix`は候補に混ぜ、`.manualMix`は`ConversionResult`に分離、`.disabled`は生成しません。ローマ字入力を用いた日本語入力では`.disabled`にした方が良いでしょう。
    ///   - keyboardLanguage: キーボードの言語を指定します。
    ///   - englishCandidateInRoman2KanaInput: `true`の場合、日本語ローマ字入力時に英語変換候補を出力します。`false`の場合、ローマ字入力時に英語変換候補を出力しません。
    ///   - fullWidthRomanCandidate: `true`の場合、全角英数字の変換候補が出力に含まれるようになります。
    ///   - halfWidthKanaCandidate: `true`の場合、半角カナの変換候補が出力に含まれるようになります。
    ///   - learningType: 学習モードを指定します。詳しくは`LearningType`を参照してください。
    ///   - maxMemoryCount: 学習が有効な場合に保持するデータの最大数を指定します。`0`の場合`learningType`を`nothing`に指定する方が適切です。
    ///   - shouldResetMemory: `true`の場合、変換を開始する前に学習データをリセットします。
    ///   - dictionaryResourceURL: 内蔵辞書データの読み出し先を指定します。
    ///   - memoryDirectoryURL: 学習データの保存先を指定します。書き込み可能なディレクトリを指定してください。
    ///   - sharedContainerURL: ユーザ辞書など、キーボード外で書き込んだ設定データの保存されているディレクトリを指定します。
    ///   - textReplacer: 予測変換のための置換機を指定します。
    ///   - specialCandidateProviders: 特殊変換を実施する変換関数を挿入します
    ///   - experimentalZenzaiPredictiveInput: Zenzai の予測入力フォールバックを有効にします（experimental）。
    ///   - typoCorrectionMode: 通常の変換リクエストで classic typo correction をどう扱うかを指定します。
    ///   - metadata: メタデータを指定します。詳しくは`ConvertRequestOptions.Metadata`を参照してください。
    public init(N_best: Int = 10, requireJapanesePrediction: PredictionMode, requireEnglishPrediction: PredictionMode, keyboardLanguage: KeyboardLanguage, englishCandidateInRoman2KanaInput: Bool = false, fullWidthRomanCandidate: Bool = false, halfWidthKanaCandidate: Bool = false, learningType: LearningType, maxMemoryCount: Int = 65536, shouldResetMemory: Bool = false, memoryDirectoryURL: URL, sharedContainerURL: URL, textReplacer: TextReplacer, specialCandidateProviders: [any SpecialCandidateProvider]?, zenzaiMode: ZenzaiMode = .off, preloadDictionary: Bool = false, experimentalZenzaiPredictiveInput: Bool = false, typoCorrectionMode: TypoCorrectionMode = .automatic, metadata: ConvertRequestOptions.Metadata?) {
        self.N_best = N_best
        self.requireJapanesePrediction = requireJapanesePrediction
        self.requireEnglishPrediction = requireEnglishPrediction
        self.keyboardLanguage = keyboardLanguage
        self.englishCandidateInRoman2KanaInput = englishCandidateInRoman2KanaInput
        self.fullWidthRomanCandidate = fullWidthRomanCandidate
        self.halfWidthKanaCandidate = halfWidthKanaCandidate
        self.learningType = learningType
        self.maxMemoryCount = maxMemoryCount
        self.shouldResetMemory = shouldResetMemory
        self.memoryDirectoryURL = memoryDirectoryURL
        self.sharedContainerURL = sharedContainerURL
        self.metadata = metadata
        self.textReplacer = textReplacer
        self.specialCandidateProviders = specialCandidateProviders ?? KanaKanjiConverter.defaultSpecialCandidateProviders
        self.zenzaiMode = zenzaiMode
        self.preloadDictionary = preloadDictionary
        self.experimentalZenzaiPredictiveInput = experimentalZenzaiPredictiveInput
        self.typoCorrectionMode = typoCorrectionMode

        if shouldResetMemory {
            print("Warning: Passing `shouldResetMemory: true` in `ConvertRequestOptions` is deprecated. Use `KanaKanjiConverter.resetMemory` instead.")
        }
    }

    public var N_best: Int
    public var requireJapanesePrediction: PredictionMode
    public var requireEnglishPrediction: PredictionMode
    public var keyboardLanguage: KeyboardLanguage
    // KeyboardSettingのinjection用途
    public var englishCandidateInRoman2KanaInput: Bool
    public var fullWidthRomanCandidate: Bool
    public var halfWidthKanaCandidate: Bool
    public var learningType: LearningType
    public var maxMemoryCount: Int
    public var shouldResetMemory: Bool
    /// 変換用
    public var textReplacer: TextReplacer
    // ディレクトリなど
    public var memoryDirectoryURL: URL
    public var sharedContainerURL: URL
    /// providers to generate "special" candidates such as Unicode conversion.
    public var specialCandidateProviders: [any SpecialCandidateProvider]
    public var zenzaiMode: ZenzaiMode
    public var preloadDictionary: Bool
    /// Enable experimental predictive input for Zenzai fallback candidates.
    public var experimentalZenzaiPredictiveInput: Bool
    /// 通常の変換リクエストで classic typo correction をどう扱うかの設定。
    public var typoCorrectionMode: TypoCorrectionMode
    // メタデータ
    public var metadata: Metadata?

    // MARK: プライベートAPI
    package var requestQuery: RequestQuery = .default

    static var `default`: Self {
        Self(
            N_best: 10,
            requireJapanesePrediction: .autoMix,
            requireEnglishPrediction: .autoMix,
            keyboardLanguage: .ja_JP,
            englishCandidateInRoman2KanaInput: true,
            learningType: .inputAndOutput,
            maxMemoryCount: 65536,
            shouldResetMemory: false,
            // dummy data, won't work
            memoryDirectoryURL: (try? FileManager.default.url(for: .libraryDirectory, in: .userDomainMask, appropriateFor: nil, create: false)) ?? Bundle.main.bundleURL,
            // dummy data, won't work
            sharedContainerURL: Bundle.main.bundleURL,
            textReplacer: .empty,
            specialCandidateProviders: nil,
            preloadDictionary: false,
            metadata: nil
        )
    }

    public struct Metadata: Sendable {
        /// - parameters:
        ///   - appVersionString: アプリのバージョンを指定します。このデータは`KanaKanjiCovnerter.toVersionCandidate(_:)`などで用いられます。
        @available(*, deprecated, renamed: "init(versionString:)", message: "it be removed in AzooKeyKanaKanjiConverter v1.0")
        public init(appVersionString: String) {
            self.versionString = "azooKey Version " + appVersionString
        }

        /// - parameters:
        ///   - versionString: アプリのバージョンを示す文字列全体を`"MyIME Version 0.7.1"`のように指定します。このデータは`KanaKanjiCovnerter.toVersionCandidate(_:)`などで用いられます。
        public init(versionString: String = "Powererd by AzooKeyKanaKanjiConverter") {
            self.versionString = versionString
        }
        var versionString: String
    }

    package enum RequestQuery: Sendable {
        case `default`
        case 完全一致
    }

    public struct ZenzaiV2DependentMode: Sendable, Equatable, Hashable {
        public init(profile: String? = nil, leftSideContext: String? = nil, maxLeftSideContextLength: Int? = nil) {
            self.profile = profile
            self.leftSideContext = leftSideContext
            self.maxLeftSideContextLength = maxLeftSideContextLength
        }

        /// プロフィールコンテクストを設定した場合、プロフィールを反映したプロンプトが自動的に付与されます。プロフィールは10〜20文字程度の長さにとどめることを推奨します。
        public var profile: String?
        /// 左側の文字列を文脈として与えます。
        public var leftSideContext: String?
        /// 文脈の最大長を制約します
        public var maxLeftSideContextLength: Int?
    }

    public struct ZenzaiV3DependentMode: Sendable, Equatable, Hashable {
        public init(
            profile: String? = nil,
            topic: String? = nil,
            style: String? = nil,
            preference: String? = nil,
            leftSideContext: String? = nil,
            rightSideContext: String? = nil,
            maxLeftSideContextLength: Int? = nil,
            maxRightSideContextLength: Int? = nil,
            enableAlignmentSeparator: Bool = false
        ) {
            self.profile = profile
            self.topic = topic
            self.style = style
            self.preference = preference
            self.leftSideContext = leftSideContext
            self.rightSideContext = rightSideContext
            self.maxLeftSideContextLength = maxLeftSideContextLength
            self.maxRightSideContextLength = maxRightSideContextLength
            self.enableAlignmentSeparator = enableAlignmentSeparator
        }

        /// プロフィールコンテクストを設定した場合、プロフィールを反映したプロンプトが自動的に付与されます。プロフィールは10〜20文字程度の長さにとどめることを推奨します。
        public var profile: String?
        /// topicを設定した場合、話題にあった変換が自動的に優先されます。話題は10〜20文字程度の長さにとどめることを推奨します。
        public var topic: String?
        /// styleを設定した場合、文章のスタイルにあった変換が自動的に優先されます。スタイルは10〜20文字程度の長さにとどめることを推奨します。
        public var style: String?
        /// preferenceコンテクストを設定した場合、ユーザの書き方の好みに合わせた変換が自動的に優先されます。preferenceは10〜20文字程度の長さにとどめることを推奨します。
        public var preference: String?
        /// 左側の文字列を文脈として与えます。
        public var leftSideContext: String?
        /// 右側の文字列を文脈として与えます。
        public var rightSideContext: String?
        /// 左文脈の最大長を制約します
        public var maxLeftSideContextLength: Int?
        /// 右文脈の最大長を制約します
        public var maxRightSideContextLength: Int?
        /// カーソル位置に応じたalignment separatorをプロンプトと候補に挿入します。
        public var enableAlignmentSeparator: Bool
    }

    public enum ZenzaiVersionDependentMode: Sendable, Equatable, Hashable {
        case v2(ZenzaiV2DependentMode)
        case v3(ZenzaiV3DependentMode)
    }

    public struct ZenzaiMode: Sendable, Equatable {
        public struct PersonalizationMode: Sendable, Equatable {
            public init(baseNgramLanguageModel: String, personalNgramLanguageModel: String, n: Int = 5, d: Double = 0.75, alpha: Float = 0.5) {
                self.baseNgramLanguageModel = baseNgramLanguageModel
                self.personalNgramLanguageModel = personalNgramLanguageModel
                self.n = n
                self.d = d
                self.alpha = alpha
            }

            var n: Int = 5
            var d: Double = 0.75
            var alpha: Float = 0.5
            var baseNgramLanguageModel: String
            var personalNgramLanguageModel: String
        }
        public static let off = ZenzaiMode(
            enabled: false,
            weightURL: URL(fileURLWithPath: ""),
            inferenceLimit: 10,
            requestRichCandidates: false,
            versionDependentMode: .v3(.init())
        )

        /// activate *Zenzai* - Neural Kana-Kanji Conversiion Engine
        /// - Parameters:
        ///    - weight: path for model weight (gguf)
        ///    - inferenceLimit: applying inference count limitation. Smaller limit makes conversion faster but quality will be worse. (Default: 10)
        ///    - requestRichCandidates: when this flag is true, the converter spends more time but generate richer N-Best candidates for candidate list view. Usually this option is not recommended for live conversion.
        ///    - personalizationMode: values for personalization.
        ///    - versionDependentMode: specify zenz model version and its configuration.
        public static func on(weight: URL, inferenceLimit: Int = 10, requestRichCandidates: Bool = false, personalizationMode: PersonalizationMode?, versionDependentMode: ZenzaiVersionDependentMode = .v3(.init())) -> Self {
            ZenzaiMode(
                enabled: true,
                weightURL: weight,
                inferenceLimit: inferenceLimit,
                requestRichCandidates: requestRichCandidates,
                personalizationMode: personalizationMode,
                versionDependentMode: versionDependentMode
            )
        }
        var enabled: Bool
        var weightURL: URL
        var inferenceLimit: Int
        var requestRichCandidates: Bool
        var personalizationMode: PersonalizationMode?
        var versionDependentMode: ZenzaiVersionDependentMode
    }
}
