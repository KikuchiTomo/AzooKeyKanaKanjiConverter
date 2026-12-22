@testable import KanaKanjiConverterModule
import XCTest

final class LongProperNounRuleTests: XCTestCase {
    private func store(_ rule: LongProperNounRule?) -> DicdataStore {
        let store = DicdataStore(dictionaryURL: URL(fileURLWithPath: "/dev/null"))
        store.longProperNounRule = rule
        return store
    }

    private func element(_ word: String, _ ruby: String, cid: Int = CIDData.人名一般.cid, value: PValue) -> DicdataElement {
        DicdataElement(word: word, ruby: ruby, cid: cid, mid: MIDData.一般.mid, value: value)
    }

    func testLowValueLongNamesAreKeptOnlyWithRule() {
        let name = element("山田太郎丸", "ヤマダタロウマル", value: -17.9)
        XCTAssertTrue(store(nil).shouldBeRemoved(data: name))
        XCTAssertFalse(store(.init(minimumRubyCount: 5, minimumValue: -20)).shouldBeRemoved(data: name))
    }

    func testRuleKeepsOnlyLongProperNounsAboveMinimum() {
        let store = store(.init(minimumRubyCount: 5, minimumValue: -20))
        // 値が下限に届かない語、短い語(小さい字は数えない)、固有名詞でない語、読みのままの語は、これまでどおり使わない
        XCTAssertTrue(store.shouldBeRemoved(data: element("山田太郎丸", "ヤマダタロウマル", value: -60)))
        XCTAssertTrue(store.shouldBeRemoved(data: element("建久", "ケンキュウ", value: -18)))
        XCTAssertTrue(store.shouldBeRemoved(data: element("研究会合", "ケンキュウカイゴウ", cid: CIDData.一般名詞.cid, value: -18)))
        XCTAssertTrue(store.shouldBeRemoved(data: element("ヤマダタロウ", "ヤマダタロウ", value: -18)))
        // もともと使う語は、短くても使う
        XCTAssertFalse(store.shouldBeRemoved(data: element("研究", "ケンキュウ", cid: CIDData.一般名詞.cid, value: -8)))
    }
}
