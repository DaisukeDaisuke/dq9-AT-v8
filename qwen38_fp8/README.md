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


## 誤報・過去入力の追加検証

実フレームを扱う検証はすべて非公開の作業場所で実行する。見本・入力・正解表は上記の専用パック、視覚部は10層以上、出力は ten.py と ten_audit.py の実行後を想定。動画とROMのパスは利用権のある手元のファイルを指定する。領域・時刻・ラベルの記録がない新規動画ではなく、既存の14件（該当IDの正解時点と旧誤報時点の和集合）に特化した検証である。出力判定後に対象を選んだ原因診断であり、独立検証ではない。

~~~sh
export MKVS=/path/to/mkvs
export ROM=/path/to/jpn.nds
python3 gallery10.py
python3 history.py
python3 context10.py
python3 frames_context.py
python3 diagnose10.py
python3 rom_icon.py
python3 icon10.py
python3 icon10.py --vectors
python3 temporal10.py
python3 cross4.py
python3 ghost10.py
python3 gate10.py
~~~

gallery10.py は10層の参照ベクトルをローカルで再作成する。history.py は60fpsのMKVから 90、60、30フレーム前と現在を入力用に確定。context10.py と frames_context.py は別に前後の証跡を作る。diagnose10.py は誤報への投票ごとに同状態・同位置で敵だけを消したROM見本との類似度を比較し、また前後時刻を単独推論。ここでの後続観察は時間入力には使わない。history/ と context10/ が私有資料から復元済みなら、対応する2つの抽出は不要。顔やテキストを含み得る原フレームや動画断片、復号したスプライト、負例を含む画像や特徴、判定用ラベルは公開しない。

rom_icon.py は日本版ROMのNitroFSから24×24の警告の吹き出しを読む。色・透明度をメモリ内で復号するだけで、素材ファイルは書き出さない。icon10.py はマスク内色相関0.8以上かつ候補中心が描画部分にあるとき除外する対照。--vectors は同じ10層でROMアイコンの参照を抽出し、アイコンが敵見本を上回るセルを投票対象から外す実験。両方式は別々に評価。いずれも結果確認後の仮説であり、標準の detect.py は変更していない。

temporal10.py は各画像に同じ前処理を行い、Conv3Dの時間方向へ2枚ずつ並べる。公式視覚ブロックは2組の間でAttentionを分ける（native）。第10ブロックだけ2組間にAttentionを広げた実験（linked10）は独自変更。cross4.py は4枚を独立に第9層まで通した後、第10層だけ4枚間にAttentionを広げる独自変更。いずれも重みは不変。ghost10.py は前の1枚だけを独立入力した結果と照合。gate10.py は現在の単画像出力が時系列出力でも同種・同位置かを確認して落とすだけの外部処理。これはモデル内部の時間推論ではない。全220時点にあった対象IDの候補を全て検証しているため外部棄却のみは220時点を採点可能だが、時系列直接出力の比較は14時点のみに限る。

results/temporal_scores.json は該当処理が完了している場合に収録。各条件の出力座標と集計で、正解枠は含めない。postevent は後続時刻を含む単画像の事後観察。各種の独自実験は前処理や時間入力の違いを明示するためのもので、モデル本体の公式動画ベンチマークではない。

### 追加検証から分離した実行版

confirm10.py は現画面の10層検出器と、0.5秒前＋現在の2枚を時間方向に結合した同じ視覚部を使用。物体の数も正解表も時刻表も入力しない。数値ID 3の候補だけ、現在の出力中心が2枚同時入力でも同じIDの枠内にある場合に残す。過去側の出力を単独で足すことはない。これは外部の確認処理で、動画4枚を見てモデルが直接採否を決める処理ではない。初期状態ではROMの「！」を独立した除外クラスとして照合する。--alerts pixels は色相関の対照、--alerts off はROMを使わない対照。評価済みの参照一式と10層の重みが必要。GPUは未測定。

~~~sh
export ROM=/path/to/jpn.nds
python3 confirm10.py --fields old_500ms.png current.png --out result.json
python3 confirm10.py --mkv /path/to/clip.mkv --ticks 989 1043 --out clip_result.json
~~~

test_confirm10.py は保存された14時点の直近2枚をこの実行版で入力し、個別に記録した判定結果と種・座標が一致するか検査。時系列検証一式を作った後、test_confirm10.py、gate10.py の順に実行すれば追加の整合確認も行う。モデル内部の最新組のみに関しては同じ2枚を符号化すれば足りるため、実行版では古い2枚を復号しない。

## 元を固定したコピーへの実験的な差分

既定の検出器は変更しない。patch_copy.py は、10層版をRAMに2つ作り、第10ブロックの MLP 出力行列だけをコピー上で解析的に変更する。一度見逃しを見た画像の1セルを選んだ局所編集。トレーニング、勾配更新、総当たり、モデルの保存は行わない。選択例での改善を別動画での性能とは扱わない。推論時には正解表、フレーム時刻の条件分岐、種名、プロンプトは使わない。編集の作成時に限り、手元に保管した校正フレーム1枚と元の参照画像が必要。新しい動画を調べる場合も校正フレームは固定する。

~~~sh
# 10層の前処理、重み、元の私有入力パックを準備。ROMの指定は上記と同様。
python3 patch_copy.py --fields old_500ms.png current.png --out edited.json
python3 patch_copy.py --mkv /path/to/clip.mkv --ticks 1043 1165 --out edited_clip.json
~~~

高速再検証は下記。10層の特徴、参照索引、時系列の原実験を再現した後に実行する。私有再現資料に診断用のJSON、history/、patch_new/、目視採点表がある場合は、入力パックの展開後に gallery10.py、続いて下記の順に実行。QPATCH_CACHE は任意。省略時は作業場所の patch_features/ に非公開の一時特徴を作る。最初は空の保護ディレクトリを使うこと。約1.6GB必要。patch_time.py の時系列入力と patch_cache9.py の参照・クエリは第9層末まで変更なし。モデルを保存せずに同じ入力を第10層の編集前後で比較する。--cached-prefix を付けると patch_copy.py も同じ参照キャッシュを再利用できる。

~~~sh
python3 patch_probe10.py
python3 patch_cache9.py
python3 patch_time.py
python3 patch_local.py
# patch_new/ が手元になければ、MKVS 指定で patch_new_frames.py を先に実行する
python3 patch_neighbours.py
python3 patch_verify.py
~~~

patch_ops.py は編集式、行列のコピー前後のハッシュ検証、時間畳み込みの別実験。patch_neighbours.py は編集の基準とした画像を含めず、近い時刻の22画像を処理してから、別途保管した patch_new_truth.json を使って対象IDだけを集計する。patch_verify.py は保存済み出力からの再採点のみ（NumPy/SciPy）。results/patch_scores.json は処理後の数値のみで、重みの差分・活性値のベクトル・判定用ラベルは含めない。遠い時刻、別の映像やROM環境での汎化性能は未確認。

patch_review.py は追加22画面の当初の採点と再確認を併記する検査。私有の patch_review_truth.json が必要。元の220時点の採点・出力には影響しない。
