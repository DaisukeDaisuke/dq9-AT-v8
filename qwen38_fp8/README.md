# Qwen3.8-27B-FP8: frozen visual prefix for full-field image matching

DQ9の下画面全体から、参照画像と一致する位置と数値IDを求める独立実験。質問文・種名・言語モデル・既存検出器の候補は使わない。追加学習なし。モデルは [公式FP8版](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) の視覚部を切り出す。FP8版の視覚部はBF16であり、FP8で畳み込みやAttentionを計算するコードではない。

## 公開範囲

このディレクトリには実行・再計算用コード、公式配布元を固定したハッシュ、処理後の数値JSONのみを含む。ROM・MKV・切り出し画像・画像特徴・モデル重み・手作業の正解表・私有URLは含めない。Git管理外の空ディレクトリにコードをコピーし、ローカルデータはそこにだけ置く。テストの入力一式は別途保管した非公開パック。画像がない場合も results/overview.json、results/paired_scores.json で集計値を確認できる。

## 準備

CPython 3.12。対象環境に合うPyTorch 2.8.0を入れた後で実行。CPU再現では英数IDの参照リストのみ使う。操作はこのディレクトリをコピーした独立作業場所で行う。シェルの一時ファイル、特定の絶対パス、既存検出器のリポジトリへの依存はない。

~~~sh
sha256sum -c PUBLIC.sha256
python3 -m pip install -r requirements.txt
export VTHREADS=6 OPENBLAS_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=3
python3 download_fp8.py 10
python3 verify_prefix.py 10
~~~

[指定リビジョン](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81) の outside.safetensors をRangeで読む。第10層末は313,639,744バイト。9、10a（第10層のAttention＋残差の直後、norm2/MLP前）、10、12から選択。全部の伝達診断を行う場合のみ最初から27を取得。言語部、mergerは取得不要。checkpoint.json は構造と層別重量、comparison.json はテンソルごとのdtype・shape・SHA256、provenance.json は設定・ヘッダと取得範囲のダイジェスト。probe_fp8.py は別フォルダでの任意の構造確認。download.py 27 と compare.py は通常版の同範囲との照合を独自にやり直す場合専用で、通常版を推論には使わない。

## 任意の自前参照を使う

各画像は256×192、マスクは同サイズで対象を白、その他を黒とする。複数画像・複数姿勢を使える。見本IDは0〜65535の整数。敵なしの参照画像も最低1枚用意する。次のような gallery.json と画像を自分の非公開領域に作成。マスクは見本にだけ必要で、検出対象には不要。

~~~json
[{"image":"positive.png","objects":[{"id":1,"mask":"mask.png"}]},{"image":"negative.png","objects":[]}]
~~~

~~~sh
python3 make_refs.py /path/to/gallery.json
python3 capture.py 10 --refs-only
python3 detect.py --stop 10 --fields /path/to/field.png --out private_result.json
~~~

pred は [数値ID, 最大相対差, [左,上,右,下]] の配列。相対差は確率ではない。左上原点、単位は入力画素。--mkv FILE --ticks T1 T2 では対象レイアウトの1920×1080・AV1ファイルを使う。tickはファイル先頭から1/15秒単位。--device cuda --bf16 は視覚部の計算精度を変更するオプション。GPU速度は未測定。CPUではBF16からFP32に展開し、評価用特徴を一度FP16に丸め、照合はFP32。

## 既存実験の私有パックを使う場合

別の空ディレクトリで行う。PK は権限のあるローカルの入力ZIPのパス。公開側にアクセス先は置かない。無印のMKVを復号し直す場合以外、元の動画やROM環境は不要。私有パックを使う場合は make_refs.py を呼ばない。

~~~sh
python3 bundle_inputs.py install "$PK"
python3 bundle_inputs.py check
cp results/*.json .
python3 summarize.py
python3 compare_max.py
~~~

summarize.py は comparison_scores.csv と summary.json を出力。IoU 0.3以上で種も一致、0.5以上、出力中心が目視枠内、位置のみ等を1対1対応で別集計。compare_max.py は共通209時点で従来のmaxの報告点と本方式の予測中心を同じ枠内条件で再集計。従来の点は足元寄りなので、目視で同個体でも外れる場合がある。種不明は位置だけに数える。max209.json は比較専用、検出器は使用しない。元の候補緩和ZIPと再採点ZIPをこの順に2引数で与えれば作り直せる。

## 実験の全再計算

下の一連の実験には取得済みの27層の視覚部が必要。10層の通常推論だけなら不要。まず私有入力パックを展開する。ギャラリーを変えた場合に既存特徴を再利用しない。

~~~sh
python3 download_fp8.py 27
python3 verify_prefix.py 27
python3 capture.py 12
python3 retrieval.py
python3 intervene.py
python3 footprint.py
python3 branch.py
python3 ten.py
python3 causal.py
python3 trace514.py
python3 ten_trace.py
python3 audit_paths.py
python3 metal.py
python3 metal_erasure.py
python3 metal_control.py
python3 singletons.py
python3 ten_audit.py
python3 transfer10.py
python3 summarize.py
python3 compare_max.py
~~~

ten.py は同じ前向き計算から第9層末・第10層MLP前・第10層末を抽出。ten_trace.py はMLPを実際に省略した場合も検証。ten_audit.py は第10層判定の誤りのうち特定IDの誤報だけを取り出し、正負見本を固定して各AttentionとMLPの寄与、対照介入を調べる。metal_control.py と transfer10.py は出力確認後に選んだ見本除去で、未見データの精度ではなく実験上の切り分け。結果は detect.py には反映していない。診断の出力には私有データが含まれ得るため再公開しない。

元ファイルからの私有入力再生成は任意。prepare.py には MKVS と HFZIP、元の正解表との照合には RESCORE、任意の画素照合には CACHE を環境変数で渡す。reference_recipe.py は CORPUS と TWIN（以前の私有ROMリプレイ）。references.py を使う場合は ROMBANK も必要。export_inputs.py は TWIN から同一状態の表示あり・なしを取り出す。smoke.py は MKVS を指定して実ファイルと検出出力を照合。frames10.py は MKVS を指定して誤報の元画像と位置確認用PDFを私有領域にだけ生成。入力パックには小さな下画面だけがあり、無加工の元画面を書き出すにはMKV本体が別途必要。

