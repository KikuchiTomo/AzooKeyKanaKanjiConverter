import Foundation

extension RegisteredNode {
    /// 始点からこのノードまでの表記の，終わりの count 字と，それが表記の全部かどうか
    func trailingScalars(_ count: Int) -> (scalars: [Unicode.Scalar], isWhole: Bool) {
        var reversed: [Unicode.Scalar] = []
        reversed.reserveCapacity(count)
        var current: RegisteredNode? = self
        while let node = current {
            for scalar in node.data.word.unicodeScalars.reversed() {
                if reversed.count == count {
                    return (reversed.reversed(), false)
                }
                reversed.append(scalar)
            }
            current = node.prev
        }
        return (reversed.reversed(), true)
    }
}

extension LatticeNode {
    /// values(prevs の各経路にこのノードを足した値)に，表記の点を足す
    func addPathScores(_ scorer: ConvertRequestOptions.PathScorer?) {
        guard let scorer, !self.data.word.isEmpty else {
            return
        }
        for index in self.values.indices where index < self.prevs.count {
            let history = self.prevs[index].trailingScalars(scorer.historyCount)
            self.values[index] += PValue(scorer.score(history.scalars, history.isWhole, self.data.word))
        }
    }

    /// prevs[index] の経路にこのノードを足した文の，文末の点
    func endPathScore(_ index: Int, _ scorer: ConvertRequestOptions.PathScorer?) -> PValue {
        guard let scorer else {
            return 0
        }
        let before = self.prevs[index].trailingScalars(scorer.historyCount)
        let all = before.scalars + Array(self.data.word.unicodeScalars)
        return PValue(scorer.score(Array(all.suffix(scorer.historyCount)), before.isWhole && all.count <= scorer.historyCount, nil))
    }
}
