//
//  LatticeNode.swift
//  Keyboard
//
//  Created by ensan on 2020/09/11.
//  Copyright © 2020 ensan. All rights reserved.
//

import Foundation

/// ラティスのノード。これを用いて計算する。
public final class LatticeNode {
    /// このノードが保持する辞書データ
    public let data: DicdataElement
    /// `prevs`の入れ物。同じ位置から始まり左の品詞が同じノードは，同じ経路の一覧を持つので，1つを共有する(`NextNodeGroups`)
    private(set) var registeredPrevs: RegisteredPrevs?
    /// このノードの前に来ているノード。`N_best`の分だけ保存する
    var prevs: [RegisteredNode] {
        get {
            self.registeredPrevs?.nodes ?? []
        }
        set {
            self.registeredPrevs = newValue.isEmpty ? nil : RegisteredPrevs(nodes: newValue, ownerCount: 1)
        }
        _modify {
            // 共有している一覧は，ほかのノードに影響しないように写してから書き換える
            let store: RegisteredPrevs
            if let current = self.registeredPrevs, current.ownerCount == 1 {
                store = current
            } else {
                store = RegisteredPrevs(nodes: self.registeredPrevs?.nodes ?? [], ownerCount: 1)
                self.registeredPrevs = store
            }
            yield &store.nodes
        }
    }
    /// `prevs`の各要素に対応するスコアのデータ
    var values: [PValue] = []
    /// inputData.input内のrange
    var range: Lattice.LatticeRange {
        didSet {
            self.registeredNodePayload = nil
        }
    }
    private var registeredNodePayload: RegisteredNodePayload?
    private var cachedIsRemoved: Bool?

    /// 変換に使わない，値の低すぎる語か(`DicdataStore.shouldBeRemoved(data:)`)。1キーごとに何度も聞くので，1回だけ計算する
    func shouldBeRemoved(_ dicdataStore: DicdataStore) -> Bool {
        if let cachedIsRemoved {
            return cachedIsRemoved
        }
        let isRemoved = dicdataStore.shouldBeRemoved(data: self.data)
        self.cachedIsRemoved = isRemoved
        return isRemoved
    }

    /// `EOS`に対応するノード。
    static var EOSNode: LatticeNode {
        LatticeNode(data: DicdataElement.EOSData, range: .zero)
    }

    init(data: DicdataElement, range: Lattice.LatticeRange) {
        self.data = data
        self.values = [data.value()]
        self.range = range
    }

    /// ほかのノードと共有する入れ物を持たせる
    func share(_ prevs: RegisteredPrevs) {
        self.registeredPrevs = prevs
        prevs.ownerCount += 1
    }

    /// `prevs`の`index`番目の経路にこのノードを足した経路
    func registeredPath(_ index: Int, constraintState: (matched: Int, total: Int)? = nil) -> RegisteredPath {
        let payload: RegisteredNodePayload
        if let registeredNodePayload {
            payload = registeredNodePayload
        } else {
            payload = RegisteredNodePayload(data: self.data, range: self.range)
            self.registeredNodePayload = payload
        }
        return RegisteredPath(payload: payload, prev: self.registeredPrevs?.nodes[index], constraintState: constraintState)
    }

    /// `LatticeNode`の持っている情報を反映した`RegisteredNode`を作成する
    /// `LatticeNode`は複数の過去のノードを持つことができるが、`RegisteredNode`は1つしか持たない。
    func getRegisteredNode(
        _ index: Int,
        value: PValue,
        constraintState: (matched: Int, total: Int)? = nil
    ) -> RegisteredNode {
        RegisteredNode(path: self.registeredPath(index, constraintState: constraintState), totalValue: value)
    }

    /// 再帰的にノードを遡り、`CandidateData`を構築する関数
    /// - Returns: 文節単位の区切り情報を持った変換候補データのリスト。
    /// - Note: 最終的に`EOS`ノードにおいて実行する想定のAPIになっている。
    func getCandidateData() -> [CandidateData] {
        self.prevs.map {$0.getCandidateData()}
    }
}
