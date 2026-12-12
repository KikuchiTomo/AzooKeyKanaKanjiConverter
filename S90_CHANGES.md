# s90.tokyo IME の独自の変更

このフォークは [s90.tokyo IME](https://github.com/KikuchiTomo/s90.tokyo-IME) が使う．azooKey の main に追いつくときは，ここにある変更が残っているかを確かめる．

| コミット | 変更 | 使うところ |
|---|---|---|
| 5d2fd77 | ローマ字の母音の取り違え(i と u など)と，同じキーの重なり(oo など)を，打ち間違いの訂正(`experimentalRequestTypoCorrection`)で扱う | 日本語の打ち間違いの補正 |
| 65ad4ff | ローマ字の打ち忘れ(母音・同じ文字)と余分な母音を，打ち間違いの訂正で扱う | 同上(「tututa」→「釣った」，「kyouhaitenki」→「いい天気」) |
| 75c0fbb | 前のキーと同じ文字の打ち忘れの手間を半分にする | 同上 |
| 3abef16 | 動的ユーザ辞書の語の読みの途中では，本体の辞書(LOUDS)に続きが無くても探索を打ち切らない．動的ユーザ辞書の語を読みで引く索引を作る | 取り込んだ辞書の語を文の途中でも候補に出す |
| e2e7de4 | 打ち間違いの訂正の候補で，点数が同じものの並びを訂正後の入力で決める．インクリメンタルな探索と全体の探索の結果が実行ごとに食い違うのを防ぐ | 日本語の打ち間違いの補正 |
| ae24956 | 与えた入力(ほかの方法で作った訂正の候補)を，打ち間違いの訂正と同じ言語モデルで採点する口(experimentalScoreTypoInputs) | 1 か所の打ち間違いを全部試す訂正の候補を文脈で比べる |
| 5d88aa8，80ae5ae | 打ち間違いの訂正の LM の補助キャッシュを，composition の終了(`stopComposition`)で捨てずに変換器の寿命で持つ．左文脈ごとに状態の木を持ち，増分 checkpoint を入力ごとに複数持って，前に探した入力を先頭に含む入力なら途中から探す．`experimentalRequestTypoCorrection` と `experimentalScoreTypoInputs` に取り消し(`shouldStop`)を足す．保持する分布の数に上限を置く | 打ち間違いの補正を速くする．打っているあいだに前もって求め，取り消しても途中までの探索を次に使う |
| d1c034a，79de67f，2ad219d | 与えた表記を，共通の先頭を 1 つの節にまとめた木(検証木)にし，1 回の `llama_decode` で各表記の log P(表記, 出力の終わり \| 読み, 文脈) を求める口(`experimentalScoreCandidates`)．候補ごとに系列 ID(2 から)を割り当て，プロンプトの KV は評価の系列から写す．出力の終わりは語彙の「</s>」で測る．評価した木のトークンの数と，評価し直したプロンプトのトークンの数も返す(時間の見積もりに使う) | 候補の 2 番目から後ろを文脈で並べ替える(Hajime IME の ADR 0016) |
| 8a2e534 | llama.cpp を b4846 から b9637-azookey.1 に上げる(Qwen3 系のモデルを読むため)．KV は `llama_memory_*` で扱い，評価・入力予測・検証木の系列(2 + 32)を 1 つの KV(`kv_unified`)に置く．macOS では終了時に Metal の residency set の GGML_ASSERT で止まるので `GGML_METAL_NO_RESIDENCY` を設定する．Windows では CPU の命令ごとの ggml-cpu-*.dll を llama.dll と同じ場所から読む(`ggml_backend_load_all_from_path`)．Windows 向けのヘッダーも同じ版にする | Hajime IME の Zenzai と，jinen-v2 を読む(ADR 0016 の案 2) |
| 6b7423c | Zenzai の評価で，バッチ(512 トークン)に入りきらない長さのトークン列を足す前に確かめ，評価できなかったものとして返す．確かめないと，250 字を超える読みを打ち続けたときにバッチの外に書き込んで止まる | 長い読みを確定せずに打ち続けたとき |
| 275ff03 | Linux でも，CPU の命令ごとの libggml-cpu-*.so を libllama.so と同じ場所から実行時に選んで読む(GGML_BACKEND_DL)．読まないと「no backends are loaded」でモデルを読めない | Linux 版で Zenzai を使う |
| c6a9ba4 | 文全体の候補の文字列に外の言語モデルの点数(対数)を付ける口(`ConvertRequestOptions.candidateRescorer`)．Zenzai を使わない変換で，辞書のコストの上位 `candidateRescoreCount` 件にこの点数を足して並べ直す | 古典的な変換で同音の語を前後の文字のつながりから選ぶ(Hajime IME の文字 n-gram の言語モデル) |
| 0bd95be | Linux で，Zenzai と jinen の推論のスレッドの数を，プロセスに割り当てられた CPU(`/proc/self/status` の `Cpus_allowed_list`)と cgroup v2 の CPU 時間の上限(`/sys/fs/cgroup/cpu.max`)の小さいほうに合わせる．Foundation の `activeProcessorCount` はどちらも見ないので，コンテナや taskset で絞った環境では使える CPU より多いスレッドで推論し，待ち合わせの空回りで桁違いに遅くなる．絞っていない環境とほかの OS では変わらない | コンテナや CPU を絞った環境で Zenzai を使う(評価・CI) |
| 711d061 | ラティスの N-best で，同じ表記になる経路(語の区切りや品詞だけが違う経路)を点の高い 1 本にまとめる指定(`ConvertRequestOptions.mergesSameSurfacePaths`)．経路ごとに表記のハッシュを持ち，次のノードに登録するときに同じハッシュの経路と比べる．N_best を増やさずに文全体の候補の種類が増える | 古典的な変換で，文全体の候補に正しい文が入る割合を上げる |
| (このコミット) | ラティスの探索の中で，経路の表記に外の言語モデルの点を足す指定(`ConvertRequestOptions.pathScorer`)．経路の終わりの文字と足す語を渡し，返った点を経路の値に足す．文末でも 1 回呼ぶ．Zenzai を使わない変換にだけ効く | AI モデルを使わない変換で，文字の並びの表を探索の中で使う(既定はオフ) |
| (このコミット) | `pathScorer` に，読みの位置で決まる語の点(`wordScore`．読みの全体と語の位置，品詞の番号を渡す)を足した．Zenzai を使わないビルドの `llama_batch_init` の代わりの関数の引数を Int32 に直した(フォーク単体でテストをビルドできる) |
| (このコミット) | 文節を確定した直後の変換で，確定した部分の表記を経路の履歴に入れる(`pathScorer` に，確定した文字に続く並びとして渡る)．前は履歴が空で，続きが文の始まりとして採点されていた |
| dc6e01e | `candidateRescorer` の点を足して 1 番目になる候補が辞書の 1 語だけのとき，その点の代わりに，辞書の値に別の点(`ConvertRequestOptions.singleWordRescorer`)を足して選び直す．文字の並びの点は「その文字で始まる文」の出やすさなので，1 語だけの入力では送り仮名の無い語(「作」)が送り仮名のある語(「作る」)より必ず高くなる | 古典的な変換で 1 語だけを変換したときに，辞書でいちばん出やすい語を 1 番目にする |
| (このコミット) | 経路の点(`pathScorer`)を足した変換でも，1 語だけの入力を選び直す(`ConvertRequestOptions.singleWordDetector`)．候補に 1 語のものがあるとき，経路の点なしで求め直した並びの 1 番目が辞書の 1 語なら，経路の点を足さない変換と同じ候補を返す．経路の点は 1 語だけの入力を 2 語に分けることがある(かくす → 各ス) | 探索の中で言語モデルの点を足す変換で，1 語だけの入力の結果を今までの変換と同じにする |
| (このコミット) | 辞書データを取り出す順番を決める．`getDicdataFromLoudstxt3` はシャードの番号の順に読み，`movingTowardPrefixSearch` は辞書を引いた順と読みの短い順に返す．予測変換の添字は小さい順に渡し，学習の一時記憶の `prefixMatch` は子のノードを文字の ID の順にたどる．前は `Dictionary` と `Set` の並びのままで，この並びは実行ごとに変わるので，値が同じ候補の順番と，読みの長さだけが違う同じ表記の語のどちらが候補に残るか(`getUniqueCandidate`)が，実行ごとに変わっていた | 同じ入力には，いつも同じ候補を同じ順番で出す(変換の結果を 1 行ずつ比べて確かめられる) |
| (このコミット) | 文全体の候補の再ランキングに，候補そのものと読みを渡す指定(`ConvertRequestOptions.candidateDetailRescorer`)を足す．語の並びや品詞から点を作る再ランキングに使う．`Candidate.clauseConnectionValue` に，文節のつながりの点の合計を入れる．渡さなければ今までと同じ |
| (このコミット) | ラティスの N-best の計算を速くする(出力は変わらない)．同じ位置から始まり左の品詞が同じノードには，いつも同じ経路が同じ値で登録されるので，経路の一覧を 1 つだけ作って共有する(`NextNodeGroups`)．登録のたびに確保していた経路の中身は，つなぐ先に依らない部分(`RegisteredPath`)に分けて 1 回だけ作る．枠が埋まっていて登録されるものが無い組は先に飛ばす | 打つたびの変換の時間のうち，経路の登録と値の計算が大きな割合を占めていた |
