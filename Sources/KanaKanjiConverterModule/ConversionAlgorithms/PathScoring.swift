import Foundation

extension LatticeNode {
    /// values(prevs の各経路にこのノードを足した値)に，表記の点と，読みの位置で決まる語の点を足す
    func addPathScores(_ scorer: ConvertRequestOptions.PathScorer?, reading: [Character] = [], indexMap: LatticeDualIndexMap? = nil) {
        guard let scorer, !self.data.word.isEmpty, !self.prevs.isEmpty else {
            return
        }
        let scores = scorer.score(self.prevs.map { $0.history }, self.data.word)
        var wordScore: Float = 0
        if let score = scorer.wordScore, let indexMap,
           let start = indexMap.dualIndex(for: self.range.startIndex).surfaceIndex,
           let end = indexMap.dualIndex(for: self.range.endIndex).surfaceIndex, start < end, end <= reading.count {
            wordScore = score(self.data.word, reading, start..<end, self.data.lcid)
        }
        for index in self.values.indices where index < scores.count {
            self.values[index] += PValue(scores[index] + wordScore)
        }
    }

    /// prevs の各経路にこのノードを足した文の，文末の点
    func endPathScores(_ scorer: ConvertRequestOptions.PathScorer?) -> [Float]? {
        guard let scorer, !self.prevs.isEmpty else {
            return nil
        }
        return scorer.score(self.prevs.map { $0.history.appending(self.data.word) }, nil)
    }
}
