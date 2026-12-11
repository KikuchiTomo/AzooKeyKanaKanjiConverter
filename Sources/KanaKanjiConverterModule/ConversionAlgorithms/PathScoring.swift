import Foundation

extension LatticeNode {
    /// values(prevs の各経路にこのノードを足した値)に，表記の点を足す
    func addPathScores(_ scorer: ConvertRequestOptions.PathScorer?) {
        guard let scorer, !self.data.word.isEmpty, !self.prevs.isEmpty else {
            return
        }
        let scores = scorer.score(self.prevs.map { $0.history }, self.data.word)
        for index in self.values.indices where index < scores.count {
            self.values[index] += PValue(scores[index])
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
