# ssr-lab

[逆転が消える境目を探す](https://nomuman.github.io/ssr-lab/demo.html#flip)。抜く一文を固定し、T を1から30まで変えた結果を比較します。いちばん近い別の判定へ移動できます。元か除外後のどちらかが同点のときは別に数えます。

[![CI](https://github.com/nomuman/ssr-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/nomuman/ssr-lab/actions/workflows/ci.yml) ・ [English](README.md)

「月980円なら高いので、契約は見送ります。」を採点すると、購入意向は5点満点で **4.23点** でした。[デモで基準文を見る](https://nomuman.github.io/ssr-lab/demo.html#price)

なぜ断りの文が高得点になるのか。日本語の自由回答を5段階の基準文と比べ、モデルや要約の有無で点数がどう変わるか調べました。実際の購入率は測っていません。

[4.23の計算を追う](docs/introduction-article.md) ・ [実験記録](REPORT.md) ・ [レビューの検証手順](validation/README.md)

## ブラウザで比べる

[docs/demo.html](docs/demo.html) を開くと、例文6組をオフラインで比較できます。グラフの棒を押すと、その段階の基準文と類似度が表示されます。月980円を断った回答Bで、最も近い1文と、6文の平均が最も高い段階を行き来してみてください。

[同じ回答のまま、順位を逆転させる](https://nomuman.github.io/ssr-lab/demo.html#flip)。無料なら試すAと、毎月500円でも使いたいB。T = 10で同じ基準文を両方から1文ずつ抜く30通りのうち、1通りだけ差が +0.256 から −0.219 まで動き、順位が変わります。変わるのは比較欄だけで、グラフとコピーには全30文を使います。

- **自由入力**　回答は1〜2件、各120文字まで。初回の計算時に jsDelivr と Hugging Face から約163 MBを取得します。回答は端末内で処理し、コピーするのは見出しと数値だけです。
- **入力に戻る**　例文に切り替える直前の入力と結果に戻ります。控えは直近の1組だけです。「入力も消す」を押すかページを離れると消えます。

デモは量子化した多言語 MiniLM、Python実験は多言語 MPNet を使うため、同じ文章でも数値が変わります。

## Pythonで再現する

Python 3.11以上とuvを使います。[Pillow の修正版](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)をビルドするため、CコンパイラとPython・JPEG・zlibの開発用ヘッダーも必要です。最初の採点時に約1.1 GBのモデルを取得します。

Python 3.10で使っていた場合は、リポジトリのルートで `uv sync --locked --python 3.11` を実行し、このプロジェクトの仮想環境を作り直します。回答データとブラウザ版はそのまま使えます。

```sh
uv run --locked python ssr_lab.py score data/protein-subscription.json
uv run --locked python ssr_lab.py evaluate
uv run --locked python benchmark.py --round6
```

上から順に、1題材の集計、全題材の評価、第6回と同じ6題材の比較を実行します。最後のコマンドから `--round6` を外すと、現在の7題材すべてを比較します。実行のたびに `benchmark.local.json` を更新し、[第6回の集計結果](benchmark_results.json)は残します。

モデルを取得せずに試せるテストもあります。デモの計算のテストにはNode.js 20以上を使います。

```sh
python -m unittest discover -s tests
node --test tests/demo.test.cjs
```

入力欄の操作は Chromium と WebKit で確認できます。

```sh
npm install --prefix .local --no-save playwright@1.65.2
.local/node_modules/.bin/playwright install --only-shell chromium webkit
NODE_PATH="$PWD/.local/node_modules" node tests/check_demo.cjs
```

エージェントから使う場合は `npx skills add nomuman/ssr-lab` でインストールするか、[スキルのディレクトリ](skills/semantic-similarity-rating/)をコピーします。[回答ファイルの形式と実行例](skills/semantic-similarity-rating/SKILL.md)もあります。採点用スクリプトは手元で動きます。回答を整えるために別のエージェントに渡す場合は、そのサービスのデータの扱いを確認してください。

## 計算方法

[Maier らが提案した Semantic Similarity Rating（SSR）](https://arxiv.org/abs/2510.08338)を参考にしました。この実験では、言語モデルが人物設定に沿って商品や価格への反応を書き、[判定基準](CONTRIBUTING.md)に沿って参照ラベルを付ける作業にも言語モデルを使っています。

1. 回答と[各段階6文、計30文の基準文](anchors_v2.json)をベクトルに変換します。
2. 段階ごとにコサイン類似度を平均し、0.01を下限にしてT乗します。初期値はT = 10です。
3. 5つの値の合計が1になるように重みを調整し、各段階の数字と重みを掛けて足します。

Tを大きくすると、最も近い段階の重みが増えます。冒頭の回答では、最も近い1文は段階2にあります。6文の類似度を平均すると、段階4が最も高くなります。

## データと結果

[全7題材](data/)で合成した回答は152件です。題材ごとに10〜12人分の人物設定を作り、それぞれ2通りの価格で答えを用意しました。各回答に1〜5の参照ラベルと、意向を一文にまとめた要約が付いています。

| 題材 | 内容 | 価格 | 件数 |
| --- | --- | --- | --- |
| `techo-ai-letter` | 日記アプリ機能：AIが月の振り返りレターを書く | 月300円 / 800円 | 24 |
| `techo-handwriting` | 日記アプリ機能：手書き入力 | 月300円 / 800円 | 24 |
| `protein-subscription` | プロテイン定期便 | 月3,500円 / 5,800円 | 20 |
| `smart-humidifier` | スマート加湿器（買い切り） | 12,800円 / 19,800円 | 20 |
| `language-app-premium` | 語学アプリの有料プラン | 月980円 / 1,980円 | 20 |
| `frozen-bento-subscription` | 冷凍弁当の定期便 | 月6,980円 / 9,980円 | 20 |
| `kids-phone-ai-qa` | キッズケータイの有料オプション：子どもがAIに音声で質問できる | 月500円 / 980円 | 24 |

### 第6回の比較（128件）

キッズケータイを追加する前の6題材で比較しました。平均絶対誤差（MAE）は参照ラベルとのずれ、価格逆転は同じ人物設定で高い価格のほうが高得点になった組の数です。順位相関は、同点に平均順位を割り当てて求めました。

| 入力 | MAE | 順位相関 | 価格逆転 |
| --- | ---: | ---: | ---: |
| 意向をまとめた一文 | 0.593 | 0.732 | 13/64 |
| 3方式の平均 | 0.646 | 0.730 | 9/64 |
| 回答全文 | 0.717 | 0.604 | 13/64 |

参照ラベルに最も近いのは要約を使ったときでした。全文、要約、文ごとの加重平均を組み合わせると逆転が減りました。手帳2題材で決めた線形補正をほかの4題材に適用すると、全文方式のMAEが0.724から0.774に上がりました。

### 第9回の比較（152件）

[直接数字を答える方法との比較](validation/direct_vs_ssr_results.json)では、回答文と参照ラベルを伏せ、人物設定、商品、価格を言語モデルに示しました。MAEは直接評価が0.454、3方式の平均が0.672、全文が0.741でした。ここでの参照ラベルも言語モデルが付けたものです。

### 購入後のレビュー

満足度の基準文を使い、レビュー本文から求めた点数と実際の星評価を比べました。データごとに星1〜5から200件ずつ選んでいます。

| 標本 | MAE | 順位相関 | KS類似度 |
| --- | ---: | ---: | ---: |
| MARC-ja | 0.797 | 0.708 | 0.856 |
| MARC-en | 0.760 | 0.736 | 0.874 |
| Yelp | 0.793 | 0.729 | 0.847 |

[日本語の実験](validation/marc_ja_results.json)では、基準文を単語だけに変えるとMAEが0.797から1.024に上がりました。文ごとに分けて重みを付けた場合も、3種類すべてで全文よりMAEが高くなりました。[第8回の集計](validation/round8_results.json)と[データ取得の手順](validation/README.md)から検証できます。

## 参加方法

[題材の追加手順](CONTRIBUTING.md) ・ [変更履歴](CHANGELOG.md) ・ [MITライセンス](LICENSE)
