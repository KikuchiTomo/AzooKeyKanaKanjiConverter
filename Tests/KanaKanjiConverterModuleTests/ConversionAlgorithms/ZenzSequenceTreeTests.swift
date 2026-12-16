@testable import KanaKanjiConverterModule
import XCTest

final class ZenzSequenceTreeTests: XCTestCase {
    /// 計画どおりに動く KV の代わり。セルの並び(足した順)と，系列ごとのセルを持つ
    private struct FakeMemory {
        struct Cell {
            var token: Int
            var position: Int
        }

        let capacity: Int
        var cells: [Cell] = []
        var sequences: [Int: [Int]] = [:]

        /// 計画を実行し，列ごとに，最後のトークンから見えるトークンの並びを返す
        mutating func run(_ plan: ZenzSequenceTree.Plan, count: Int) throws -> [[Int]?] {
            if plan.resets {
                self.cells = []
                self.sequences = [:]
            }
            for copy in plan.copies {
                XCTAssertNotEqual(copy.source, copy.destination)
                let source = copy.source.map { self.sequences[$0] ?? [] } ?? []
                XCTAssertGreaterThanOrEqual(source.count, copy.count)
                self.sequences[copy.destination] = Array(source.prefix(copy.count))
            }
            var results: [[Int]?] = Array(repeating: nil, count: count)
            for token in plan.tokens {
                let index = self.cells.count
                self.cells.append(Cell(token: token.token, position: token.position))
                XCTAssertFalse(token.sequences.isEmpty)
                for sequence in token.sequences {
                    // 系列の位置は 0 から途切れずに続く
                    XCTAssertEqual(self.sequences[sequence, default: []].count, token.position)
                    self.sequences[sequence, default: []].append(index)
                }
                let visible = self.sequences[token.sequences[0]] ?? []
                // 同じトークンを含む系列は，そこまでが同じセル
                for sequence in token.sequences {
                    XCTAssertEqual(self.sequences[sequence], visible)
                }
                // 列のセルは，位置の順に並ぶ
                XCTAssertEqual(visible, visible.sorted())
                for output in token.outputs {
                    XCTAssertNil(results[output])
                    results[output] = visible.map { self.cells[$0].token }
                }
            }
            XCTAssertLessThanOrEqual(self.cells.count, self.capacity)
            return results
        }
    }

    func testBranchesShareTheirPrefix() throws {
        let tree = ZenzSequenceTree(sequenceCount: 8, cellCapacity: 64)
        var memory = FakeMemory(capacity: 64)
        let first = try XCTUnwrap(tree.plan(paths: [[1, 2, 3]]))
        XCTAssertEqual(try memory.run(first, count: 1), [[1, 2, 3]])
        // 続きの枝は，足りないトークンだけを評価する
        let paths = [[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 6]]
        let second = try XCTUnwrap(tree.plan(paths: paths))
        XCTAssertFalse(second.resets)
        XCTAssertEqual(second.tokens.map(\.token), [4, 5, 6])
        XCTAssertEqual(try memory.run(second, count: 3), paths)
        XCTAssertEqual(tree.usedCellCount, 6)
    }

    func testPrefixOfAnotherPathIsEvaluatedOnce() throws {
        let tree = ZenzSequenceTree(sequenceCount: 8, cellCapacity: 64)
        var memory = FakeMemory(capacity: 64)
        let paths = [[1], [1, 2], [1, 2, 3], [1, 4]]
        let plan = try XCTUnwrap(tree.plan(paths: paths))
        XCTAssertEqual(plan.tokens.count, 4)
        XCTAssertEqual(try memory.run(plan, count: paths.count), paths)
    }

    func testStartsOverWhenCellsRunOut() throws {
        let tree = ZenzSequenceTree(sequenceCount: 4, cellCapacity: 6)
        var memory = FakeMemory(capacity: 6)
        XCTAssertEqual(try memory.run(try XCTUnwrap(tree.plan(paths: [[1, 2, 3, 4]])), count: 1), [[1, 2, 3, 4]])
        let plan = try XCTUnwrap(tree.plan(paths: [[1, 2, 5, 6, 7]]))
        XCTAssertTrue(plan.resets)
        XCTAssertEqual(try memory.run(plan, count: 1), [[1, 2, 5, 6, 7]])
        // どうしても入らない列は計画しない
        XCTAssertNil(tree.plan(paths: [[1, 2, 3, 4, 5, 6, 7]]))
        XCTAssertNil(tree.plan(paths: [[]]))
        XCTAssertNil(tree.plan(paths: [[1], [2], [3]]))
    }

    func testRepeatedPathIsEvaluatedAgain() throws {
        let tree = ZenzSequenceTree(sequenceCount: 4, cellCapacity: 16)
        var memory = FakeMemory(capacity: 16)
        for _ in 0 ..< 3 {
            let plan = try XCTUnwrap(tree.plan(paths: [[1, 2, 3]]))
            XCTAssertEqual(try memory.run(plan, count: 1), [[1, 2, 3]])
        }
    }

    /// でたらめな木をたどっても，どの列も自分の先頭だけを位置の順に見る
    func testRandomWalksSeeOnlyTheirOwnPrefix() throws {
        var state: UInt64 = 42
        func random(_ count: Int) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int((state >> 33) % UInt64(count))
        }
        let tree = ZenzSequenceTree(sequenceCount: 7, cellCapacity: 48)
        var memory = FakeMemory(capacity: 48)
        var evaluated: [[Int]] = [[9, 9]]
        _ = try memory.run(try XCTUnwrap(tree.plan(paths: evaluated)), count: 1)
        for _ in 0 ..< 400 {
            var paths: [[Int]] = []
            for _ in 0 ... random(3) {
                let base = evaluated[max(0, evaluated.count - 1 - random(6))]
                let path = (base.count > 12 ? Array(base.prefix(3)) : base) + (0 ... random(2)).map { _ in random(4) }
                if !paths.contains(path) {
                    paths.append(path)
                }
            }
            guard let plan = tree.plan(paths: paths) else {
                XCTFail("計画できない: \(paths)")
                return
            }
            XCTAssertEqual(try memory.run(plan, count: paths.count), paths)
            evaluated.append(contentsOf: paths)
        }
    }
}
