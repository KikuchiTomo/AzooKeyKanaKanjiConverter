import Foundation

/// 前に来ているノード(N-bestの経路)の一覧の入れ物。
/// 登録は「位置」と「次のノードの左の品詞」だけで決まるので，どちらも同じノードは1つの入れ物を共有できる。
final class RegisteredPrevs {
    var nodes: [RegisteredNode] {
        didSet {
            self.cachedHistories = nil
        }
    }
    /// この入れ物を持たせたノードの数(ノードがラティスから外れても減らさない)
    var ownerCount: Int
    private var cachedHistories: [ConvertRequestOptions.PathHistory]?

    init(nodes: [RegisteredNode] = [], ownerCount: Int = 0) {
        self.nodes = nodes
        self.ownerCount = ownerCount
    }

    /// 経路ごとの表記の終わりの文字。一覧を書き換えるまで使い回す
    var histories: [ConvertRequestOptions.PathHistory] {
        if let cachedHistories {
            return cachedHistories
        }
        let histories = self.nodes.map { $0.history }
        self.cachedHistories = histories
        return histories
    }
}

/// 遷移先のノードを，左の品詞ごとにまとめたもの。探索1回の間だけ使う。
/// 同じ組のノードには同じ経路が同じ値で登録されるので，登録は組ごとに1回で済む。
struct NextNodeGroups {
    struct Group {
        let lcid: Int
        let prevs: RegisteredPrevs
    }

    private let lattice: Lattice
    private let dicdataStore: DicdataStore
    private var inputGroups: [Int: [Group]] = [:]
    private var surfaceGroups: [Int: [Group]] = [:]

    init(_ lattice: Lattice, dicdataStore: DicdataStore) {
        self.lattice = lattice
        self.dicdataStore = dicdataStore
    }

    /// この位置から始まるノードの組。初めて使うときに作る
    mutating func groups(at index: LatticeDualIndexMap.DualIndex) -> (input: [Group], surface: [Group]) {
        var input: [Group] = []
        var surface: [Group] = []
        if let iIndex = index.inputIndex {
            if let found = self.inputGroups[iIndex] {
                input = found
            } else {
                input = self.makeGroups(self.lattice[index: .inputIndex(iIndex)].inputIndexedNodes)
                self.inputGroups[iIndex] = input
            }
        }
        if let sIndex = index.surfaceIndex {
            if let found = self.surfaceGroups[sIndex] {
                surface = found
            } else {
                surface = self.makeGroups(self.lattice[index: .surfaceIndex(sIndex)].surfaceIndexedNodes)
                self.surfaceGroups[sIndex] = surface
            }
        }
        return (input, surface)
    }

    private func makeGroups(_ nodes: [LatticeNode]) -> [Group] {
        var groups: [Group] = []
        /// 経路がまだ1つも登録されていないノードの組(左の品詞 → `groups`の添字)
        var emptyGroups: [Int: Int] = [:]
        /// すでに経路が登録されているノード(入れ物ごと)
        var registered: [ObjectIdentifier: [LatticeNode]] = [:]
        var order: [RegisteredPrevs] = []
        for node in nodes where !self.dicdataStore.shouldBeRemoved(data: node.data) {
            if let prevs = node.registeredPrevs, !prevs.nodes.isEmpty {
                if registered[ObjectIdentifier(prevs)] == nil {
                    order.append(prevs)
                }
                registered[ObjectIdentifier(prevs), default: []].append(node)
            } else if let index = emptyGroups[node.data.lcid] {
                node.share(groups[index].prevs)
            } else {
                let prevs = RegisteredPrevs()
                node.share(prevs)
                emptyGroups[node.data.lcid] = groups.count
                groups.append(Group(lcid: node.data.lcid, prevs: prevs))
            }
        }
        for prevs in order {
            let members = registered[ObjectIdentifier(prevs)] ?? []
            guard let first = members.first else {
                continue
            }
            if members.count == prevs.ownerCount {
                groups.append(Group(lcid: first.data.lcid, prevs: prevs))
                continue
            }
            // この位置の外のノードと共有しているかもしれないので，ここにあるノードだけの入れ物に分ける
            let separated = RegisteredPrevs(nodes: prevs.nodes)
            members.forEach { $0.share(separated) }
            groups.append(Group(lcid: first.data.lcid, prevs: separated))
        }
        return groups
    }
}
