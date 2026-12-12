public import Foundation

/// 裏で動いているモデルの推論を，ほかのスレッドから途中でやめさせるための印。
///
/// `KanaKanjiConverter.inferenceInterruption` に入れておくと，その変換器の変換と候補の採点は，`request` が呼ばれたら推論の途中でもやめて戻る。
/// やめたときの結果は使えない。呼んだ側は `wasInterrupted` を見て結果を捨て，そのセッションの状態も `stopComposition` で捨ててから，必要なら求め直す。
/// CPU の推論では計算の途中でやめる。GPU の推論では，1 回の推論が終わるのを待ってからやめる。
public final class InferenceInterruption: @unchecked Sendable {
    private let lock = NSLock()
    private var isRequested = false
    private var interrupted = false

    public init() {}

    /// 動いている推論をやめさせる。reset までのあいだに始まる推論もすぐにやめる
    public func request() {
        self.lock.withLock { self.isRequested = true }
    }

    /// 頼んだ印を消す。変換器を使う番が来てから呼ぶ
    public func reset() {
        self.lock.withLock { self.isRequested = false }
    }

    /// 変換か採点を始める前に，前の印を消す
    public func begin() {
        self.lock.withLock { self.interrupted = false }
    }

    /// begin のあとに，推論を途中でやめたか
    public var wasInterrupted: Bool {
        self.lock.withLock { self.interrupted }
    }

    /// 推論をやめるべきか。やめるなら，やめたことを覚える
    func interruptsNow() -> Bool {
        self.lock.withLock {
            if self.isRequested {
                self.interrupted = true
            }
            return self.isRequested
        }
    }
}

/// いま推論している呼び出しの印。native context の中断の callback が読む
final class InferenceInterruptionSlot: @unchecked Sendable {
    private let lock = NSLock()
    private var current: InferenceInterruption?

    func set(_ interruption: InferenceInterruption?) {
        self.lock.withLock { self.current = interruption }
    }

    func interruptsNow() -> Bool {
        self.lock.withLock { self.current }?.interruptsNow() ?? false
    }
}
