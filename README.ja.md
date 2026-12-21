# ssr-lab

[![CI](https://github.com/nomuman/ssr-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/nomuman/ssr-lab/actions/workflows/ci.yml) ・ [English](README.md)

「月980円なら高いので、契約は見送ります。」という回答に、買いたい度合いを表す5段階で **4.23** がつきます。[ブラウザデモ](https://nomuman.github.io/ssr-lab/demo.html#price)で「値上げへの反応」を選ぶと、どの基準文に近かったかを確認できます。

日本語の自由回答を5段階に変換する実験です。文のどこを使うか、どのモデルを選ぶかで、点数や価格ごとの順位がどう変わるかを調べました。実際の購入率は測っていません。

[4.23の計算を追う](docs/introduction-article.md) ・ [実験記録](REPORT.md) ・ [レビューの検証手順](validation/README.md)

## ブラウザで比べる

手元で試すには、このリポジトリを取得して [docs/demo.html](docs/demo.html) を開きます。例文6組は通信なしで比較できます。分布の偏りを変えたり、各段階の基準文を確認したりできます。

自分で書いた文を使うときは、ボタンを押して必要なファイルを取得します。jsDelivr と Hugging Face から約163 MBを読み込み、ブラウザ内で計算します。コピー操作でクリップボードに入るのは数値と見出しだけです。

「自由入力」を選ぶと空欄から始められます。入力後に例文を見たら、「入力に戻る」で回答と計算結果、Tの値、見ていた基準文を復元できます。例文を書き替えるか、「両方消す」を押すか、ページを離れると控えは消えます。

デモは量子化した多言語 MiniLM、以下のPython実験は多言語 MPNet を使っています。同じ文章でも数値が変わります。

## Pythonで再現する

Python 3.11以上とuvを使います。最初の採点時に約1.1 GBのモデルを取得します。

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

Tを大きくすると、最も近い段階の重みが増えます。冒頭の回答では、断っていても段階4の基準文との類似度が最も高くなりました。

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
