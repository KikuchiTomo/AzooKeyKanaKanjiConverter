//
//  all.swift
//  Keyboard
//
//  Created by ensan on 2020/09/14.
//  Copyright © 2020 ensan. All rights reserved.
//

import Algorithms
import Foundation
import SwiftUtils

extension Kana2Kanji {
    /// カナを漢字に変換する関数, 前提はなくかな列が与えられた場合。
    /// - Parameters:
    ///   - inputData: 入力データ。
    ///   - N_best: N_best。
    /// - Returns:
    ///   変換候補。
    /// ### 実装状況
    /// (0)多用する変数の宣言。
    ///
    /// (1)まず、追加された一文字に繋がるノードを列挙する。
    ///
    /// (2)次に、計算済みノードから、(1)で求めたノードにつながるようにregisterして、N_bestを求めていく。
    ///
    /// (3)(1)のregisterされた結果をresultノードに追加していく。この際EOSとの連接計算を行っておく。
    ///
    /// (4)ノードをアップデートした上で返却する。
    func kana2lattice_all(
        _ inputData: ComposingText,
        N_best: Int,
        needTypoCorrection: Bool,
        preprocessedLattice: Lattice? = nil,
        mergesSameSurface: Bool = false,
        pathScorer: ConvertRequestOptions.PathScorer? = nil,
        dicdataStoreState: DicdataStoreState
    ) -> (result: LatticeNode, lattice: Lattice) {
        debug("新規に計算を行います。inputされた文字列は\(inputData.input.count)文字分の\(inputData.convertTarget)")
        let result: LatticeNode = LatticeNode.EOSNode
        let inputCount: Int = inputData.input.count
        let surfaceCount = inputData.convertTarget.count
        let indexMap = LatticeDualIndexMap(inputData)
        let reading: [Character] = pathScorer?.wordScore == nil ? [] : Array(inputData.convertTarget)
        let latticeIndices = indexMap.indices(inputCount: inputCount, surfaceCount: surfaceCount)
        let lattice: Lattice
        if let preprocessedLattice {
            lattice = preprocessedLattice
        } else {
            let rawNodes = latticeIndices.map { index in
                let inputRange: (startIndex: Int, endIndexRange: Range<Int>?)? = if let iIndex = index.inputIndex {
                    (iIndex, nil)
                } else {
                    nil
                }
                let surfaceRange: (startIndex: Int, endIndexRange: Range<Int>?)? = if let sIndex = index.surfaceIndex {
                    (sIndex, nil)
                } else {
                    nil
                }
                return dicdataStore.lookupDicdata(
                    composingText: inputData,
                    inputRange: inputRange,
                    surfaceRange: surfaceRange,
                    needTypoCorrection: needTypoCorrection,
                    state: dicdataStoreState
                )
            }
            lattice = Lattice(
                inputCount: inputCount,
                surfaceCount: surfaceCount,
                rawNodes: rawNodes
            )
        }
        var nextNodeGroups = NextNodeGroups(lattice, dicdataStore: self.dicdataStore)
        // 「i文字目から始まるnodes」に対して
        for (isHead, nodeArray) in lattice.indexedNodes(indices: latticeIndices) {
            // それぞれのnodeに対して
            for node in nodeArray {
                if node.prevs.isEmpty {
                    continue
                }
                if node.shouldBeRemoved(self.dicdataStore) {
                    continue
                }
                // 生起確率を取得する。
                let wValue: PValue = node.data.value()
                if isHead {
                    // valuesを更新する
                    node.values = node.prevs.map {$0.totalValue + wValue + self.dicdataStore.getCCValue($0.data.rcid, node.data.lcid)}
                } else {
                    // valuesを更新する
                    node.values = node.prevs.map {$0.totalValue + wValue}
                }
                node.addPathScores(pathScorer, reading: reading, indexMap: indexMap)
                // 後続ノードのindex（正規化する）
                let nextIndex = indexMap.dualIndex(for: node.range.endIndex)
                // 文字数がcountと等しい場合登録する
                if nextIndex.surfaceIndex == surfaceCount {
                    self.updateResultNode(with: node, resultNode: result, pathScorer: pathScorer)
                } else {
                    self.updateNextNodes(with: node, nextNodes: nextNodeGroups.groups(at: nextIndex), nBest: N_best, mergesSameSurface: mergesSameSurface)
                }
            }
        }
        return (result: result, lattice: lattice)
    }

    func updateResultNode(with node: LatticeNode, resultNode: LatticeNode, pathScorer: ConvertRequestOptions.PathScorer? = nil) {
        guard let prevs = node.registeredPrevs, !prevs.nodes.isEmpty else {
            return
        }
        let paths = prevs.nodes.indices.map { node.registeredPath($0) }
        // 文末の点
        let ends = pathScorer?.score(paths.map { $0.history }, nil)
        for (index, path) in paths.enumerated() {
            let end = ends.map { index < $0.count ? PValue($0[index]) : 0 } ?? 0
            resultNode.prevs.append(RegisteredNode(path: path, totalValue: node.values[index] + end))
        }
    }

    /// N-Best計算を高速に実行しつつ、遷移先ノードを更新する
    /// - Parameter nextNodes: 遷移先のノードを，左の品詞ごとにまとめたもの。組の中のノードは経路の一覧を共有しているので，登録は組ごとに1回で済む
    /// - Parameter mergesSameSurface: 同じ表記になる経路(語の区切りや品詞だけが違う経路)は，点の高い 1 本だけを残す。
    ///   残りの枠に違う表記の経路が入るので，N-best を増やさずに文全体の候補の種類が増える
    func updateNextNodes(with node: LatticeNode, nextNodes: (input: [NextNodeGroups.Group], surface: [NextNodeGroups.Group]), nBest: Int, mergesSameSurface: Bool = false) {
        guard !(nextNodes.input.isEmpty && nextNodes.surface.isEmpty), let prevs = node.registeredPrevs, let bestValue = node.values.max() else {
            return
        }
        let ccLine = self.dicdataStore.getCCLatter(node.data.rcid).ccLine
        // 枠が埋まっていて，いちばん良い経路でも最下位を上回らない組には，登録されるものが無い
        func accepts(_ group: NextNodeGroups.Group) -> Bool {
            guard group.prevs.nodes.count == nBest, let last = group.prevs.nodes.last else {
                return true
            }
            return !(last.totalValue >= (ccLine?[group.lcid] ?? -25) + bestValue)
        }
        guard nextNodes.input.contains(where: accepts) || nextNodes.surface.contains(where: accepts) else {
            return
        }
        let word = node.data.word
        let surfaceHashes: [UInt64] = mergesSameSurface ? prevs.nodes.map { RegisteredNode.surfaceHash($0.surfaceHash, appending: word) } : []
        let values = node.values
        // このノードまでの経路。どの組に登録しても同じなので，初めて登録するときに1回だけ作る
        var paths: [RegisteredPath?] = .init(repeating: nil, count: values.count)

        func update(_ group: NextNodeGroups.Group) {
            // クラスの連続確率を計算する。
            let ccValue: PValue = ccLine?[group.lcid] ?? -25
            var nodes: [RegisteredNode] = []
            swap(&nodes, &group.prevs.nodes)
            nodes.reserveCapacity(nBest)
            // nodeの持っている全てのprevnodeに対して
            for index in values.indices {
                let newValue: PValue = ccValue + values[index]
                // 追加すべきindexを取得する
                var position = nodes.count
                while position > 0, !(nodes[position - 1].totalValue >= newValue) {
                    position -= 1
                }
                if position == nBest {
                    continue
                }
                var same: Int?
                if mergesSameSurface {
                    let surfaceHash = surfaceHashes[index]
                    same = nodes.firstIndex(where: { $0.surfaceHash == surfaceHash })
                    // 同じ表記の経路がすでにある。点の高い方だけを残す
                    if let same, same < position {
                        continue
                    }
                }
                let path: RegisteredPath
                if let made = paths[index] {
                    path = made
                } else {
                    path = node.registeredPath(index)
                    paths[index] = path
                }
                if let same {
                    nodes.remove(at: same)
                } else if nodes.count >= nBest {
                    // カウントがオーバーしている場合は除去する
                    nodes.removeLast()
                }
                // removeしてからinsertした方が速い (insertはO(N)なので)
                nodes.insert(RegisteredNode(path: path, totalValue: newValue), at: position)
            }
            swap(&nodes, &group.prevs.nodes)
        }
        for group in nextNodes.input where accepts(group) {
            update(group)
        }
        for group in nextNodes.surface where accepts(group) {
            update(group)
        }
    }
}
