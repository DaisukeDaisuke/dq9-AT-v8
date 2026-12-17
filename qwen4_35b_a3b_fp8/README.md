# Qwen4-35B-A3B-FP8: partial visual checkpoint + field replay

このディレクトリは [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e) の視覚部をローカルに再構成する。Qwen3.8のワークツリーや既存max検出器には書き込まない。再現時は公開ファイルをGit管理外の私有作業場所にコピーし、そこで実行すること。ROM、MKV、切り出し、復号素材、モデル、重みの差分、特徴キャッシュ、手作業の正解表は公開しない。

## 重みだけを取得・検査する

Python標準ライブラリのみ。CPU版の通常のPythonで実行できる。認証トークン、git-lfs、Hugging Face SDK、リモートPython、モデルの全量取得は不要。

~~~sh
sha256sum -c PUBLIC.sha256
python3 fetch_qwen4.py --layers 20 --plan-only
python3 fetch_qwen4.py --layers 20 --expected fingerprint20.json
~~~

10層だけなら両方とも --layers 10 に変更。20層のファイルを作った後に10層だけ使う場合は再ダウンロード不要。入力層と位置埋め込みを含み、ブロック番号は1始まり。mergerの6テンソル、21層以降、言語部は使わない。10層で123テンソル313,639,744 B、20層で243テンソル618,429,824 B。いずれも配布物ではBF16。ファイルの小さなヘッダは別。デフォルトの保存先は q4_weights/。別の保存先では --out で指定し、推論時は環境変数 Q4STORE で同じ場所を指定。

- 固定リビジョンの公開resolve URLから設定・indexと4シャードのヘッダを取得しSHA-256を検査。ヘッダ先頭8バイトのサイズを足し、data_offsets の終了は排他、HTTP Rangeの終了は包含として変換。10層の既知7区間は導出した結果との比較専用で、11〜20も全て実ヘッダから求める。
- 連続する選択範囲だけを既定32 MiBずつに分割。HTTP 206、Content-Range、実長を検査し、200全体応答や範囲違いは本文を読まずに失敗。ファイル名は visual-20.safetensors と visual-20.json。元キー model.visual.* のままオフセットを詰め直し、テンソル単位で検査する。中断時に .partial が残っていれば新しい空の出力先を選ぶ。
- fingerprint20.json は実取得時の元範囲・各テンソルのハッシュと形だけで、モデル本体ではない。SHA-256は範囲から再構成したローカルファイル用であり、未取得のシャード全体を検算したものではない。compare_hashes.json は旧版のテンソルと比較した記録。

## 検出する

CPython 3.12。PyTorchは対象環境に適した2.8.0を先に導入。CPU（FP32展開、照合直前の特徴をFP16に丸めてFP32化）で検証。GPU速度への外挿はしない。必ず選択した重みを上で取得しておく。実装は transformers 5.27.1 の Qwen4MoeVisionModel。画像はQwen2VLのPIL処理器を使い、元の比較と同じ256×192から512×384へ拡大、24×32パッチを維持。言語モデル、テキストの種名、推論時の正解表、旧検出器の候補は使わない。

~~~sh
python3 -m pip install -r requirements.txt
export VTHREADS=6 OPENBLAS_NUM_THREADS=1
# 自分の見本を使う場合のみ。既存パックを使う場合、このコマンドは不要。
python3 make_refs.py /path/to/gallery.json
python3 detect4.py --layers 10 20 --fields current.png --expected fingerprint20.json --out private_result.json
~~~

gallery.json 例：[{"image":"positive.png","objects":[{"id":1,"mask":"visible.png"}]},{"image":"empty.png","objects":[]} ]。各画像は256×192、参照マスクは対象部分を白、他を黒。参照IDは数値、検出対象にはマスク不要。出力は [ID, 相対差, [左,上,右,下]]、入力画像左上を原点にした画素座標で、相対差は確率ではない。--cache を指定するとローカルで作った非公開の見本キャッシュを再利用。別モデル・別の入力条件では使い回さない。

--verify は同じ視覚部で日本版ROM内の「！」を独立の除外対象にし、数値ID 3だけは過去0.5秒と現画像の2枚を一緒に視覚部に通した結果でも同種・同位置か外部確認する。過去用の入力は現在より0.5秒前。raw は単画像、icon は「！」競合後、confirmed が外部確認後、pair は検証用の2枚同時入力の直接出力。過去と現在の両方が含まれるpairを直接採用しない。

~~~sh
export ROM=/path/to/jpn.nds
python3 detect4.py --layers 10 20 --verify --fields old_500ms.png current.png --out private_check.json
python3 detect4.py --layers 10 20 --verify --mkv /path/to/clip.mkv --ticks 1043 1165 --out private_mkv.json
~~~

MKVは対象資料の1920×1080、AV1、上下左右の配置専用。tickはファイル先頭から1/15秒単位。過去画像を使う場合は8以上。--verify では除外画像を作るため空の見本が2枚以上必要。

## 固定比較の再現

別の非公開の作業場所で行う。公開コードだけで私有映像は復元できない。PK は従来の私有入力ZIP、ROM は正規に利用できる手元の日本版、MKVS は元MKVのディレクトリ。再現資料の history/ を展開済みなら、保存済み時点のペアにMKVの再復号は不要。手元で見本を変更したら必ずキャッシュも別の場所にする。入力パックと自作の見本を混ぜない。

~~~sh
python3 bundle_inputs.py install "$PK"
python3 bundle_inputs.py check
export ROM=/path/to/jpn.nds MKVS=/path/to/mkvs
python3 benchmark4.py --expected fingerprint20.json --cache local_gallery
python3 score4.py
~~~

benchmark4.py はROM参照191画面と固定226画像（主採点220＋別の6画面）を1回ずつ本体に通し、同じ処理から第10層と第20層の出力を採取。--raw-only なら「！」と時間照合を省略しROM/MKV不要。--neighbours は別の私有再現資料 patch_new/ と previous/ の採点表がある場合のみ。score4.py が後から正解表と照合。種の一致かつ出力中心が目視枠内を1対1対応で集計し、種＋IoU 0.3基準も別記。独立の汎化試験ではない。

baseline10.json は固定した[旧3.8ブランチ](https://github.com/DaisukeDaisuke/dq9-AT-v8/tree/b4f5135e6e4821d68c5584bbc4121a7f72e98507add597c7cf84687ca7ace628/qwen38_fp8)の公開数値のみ。prior.py にそのディレクトリを渡せば再生成可能。raw、icon、confirmed は未編集、copy_confirmed は校正1例を用いたコピーで、既定の比較とは区別する。推論では参照しない。

任意の同じ深さの旧版対照には独立した環境に requirements38.txt を導入し、同じ入力の作業ディレクトリで下記を実行。既に検証済みの3.8用20層以上の取得先があれば Q38STORE で指定し、download38.py を省略できる。PREFIX9_CACHE は任意。同じ旧版の patch_cache9.py で作った同一入力の検証済みキャッシュのみ使用でき、指定しない場合は最初から計算する。Qwen4の計算には3.8由来の重みも特徴も使わない。

~~~sh
python3 download38.py 20
python3 control38.py
python3 score4.py
~~~


## 同じ結果を検査する補助コード

test_fetch4.py は標準ライブラリだけで動く。HTTP 200の拒否、範囲違い、短すぎる/長すぎる本文、非メタデータへの無範囲アクセス拒否などを確認。Q4STORE を設定してある場合は、その中の本物の20層ファイルから10層相当の全123テンソルのハッシュも検算する。20層をもう一度取得する必要はない。audit_inputs.py は同じ入力パックを2つの実行環境で読み、モデル入力を比べる。公式の画像処理ライブラリは3.8で5.8.0、4で5.27.1だが、参照191と実画面226の入力がすべてバイト一致した。

~~~sh
python3 test_fetch4.py
# 旧3.8の環境でのみ
python3 audit_inputs.py 38
# Qwen4の環境で
python3 audit_inputs.py 4
python3 audit_inputs.py check
~~~

transfer4.py は旧見逃し画面で事前固定した1セルを使い、現在と過去ペアでの各Attention/MLPの残差を、正負の同じ参照方向に分解し、後半最大の正寄与を持つ枝をクエリ側で1本だけ遮断する事後検査。transfer_rocks.py は同じ枝を岩・遮蔽物の誤報事例でも検査。いずれも参照側は固定し、パラメータの変更はしない。誤報事例の診断には事前計算済みの q4_fields.json と history/ が必要。

~~~sh
python3 transfer4.py --cache local_gallery
python3 transfer_rocks.py --cache local_gallery
python3 transfer_rocks.py --cache local_gallery --occlusion
~~~

support4.py は結果を見てから設計した別の外部確認。20層で「！」と過去の確認を通ったID 3の枠について、10層の現在画像で同種の1セル以上が枠内に存在する場合だけ残す。既定の弱いセル条件（正例類似度0.35以上、相対差0.075以上）をそのまま使い、連結成分の選抜より前の結果を使用。モデル内部の判断でも独立の汎化検証でもない。detect4.py の既定版は変更しない。

~~~sh
# 一回の順伝播から10層・20層を読み、必要なときに過去ペアを1回追加
python3 support4.py --cache local_gallery --fields old_500ms.png current.png --out private_support.json
# 保存済みの旧出力を検査する場合のみ。追加22時点も検査する場合は --neighbours を付ける
python3 support4.py --cache local_gallery
python3 test_support4.py --cache local_gallery
python3 score4.py
python3 evidence4.py
~~~

test_support4.py は4つの診断画面をラベル参照なしの実行経路に通し、保存値と比較。evidence4.py は個人用の誤報確認PDFを生成、PDFや画像は公開しない。公開側 results/ の数値から再採点するには、同じ私有パックを復元したディレクトリで cp results/*.json . を実行。隣接画面の q4_neighbours.json と q38_neighbours.json は別の私有採点表が必要。同じ映像の近隣フレームは独立な個体ではない。


追加照合を同じ条件で3.8にも適用する場合は、3.8環境で control38.py を完了してから support38.py を実行。隣接画面があれば --neighbours を付ける。過去の公式3.8用 gallery10.py の非公開出力を --gallery で再利用できるが、指定しなければ191枚から作り直す。採点は両方の出力を置いた後、score4.py を再実行する。

## 同一映像の主比較

主評価は220時点・130対象、同種かつ出力中心が目視枠内、正解／余計／見逃し。3.8・10層→4・10層で単画像メタルは8/5/1→8/8/1、3.8・20層→4・20層は9/14/0→9/27/0。「！」と過去確認後のメタルは10層で8/0/1→6/0/3、20層で9/5/0→9/10/0。メタル誤報を減らす目的では単純置換を推奨しない。ただし20層の過去確認後に限って全種の合計は122/37/8→125/32/5に改善。候補の取り方と何を誤報とするかは分けて比較する。事後の投票追加は本比較とは別。

## 第0〜20層の信号と候補層を検証する

この節は基準の10・20層を上書きしない別実験。層番号は入力部を0、transformer blockを1始まりで数える。110は第10層Attentionの残差加算直後・MLP前。各タップはROM見本も同じ位置から読み出す。照合や棄却条件、入力時刻、上下画面の選択を変えない。

~~~sh
# 公式の固定20層を両方用意。モデルごとに別Python環境を使う。
# --cache は明示した空の非公開ディレクトリに作られる再生成可能な特徴キャッシュ。
python3 trace_depth.py --model 4 --probes depth_probe.json --cache q4_private_cache --out depth4_trace.json
python3 trace_depth.py --model 38 --probes depth_probe.json --cache q38_private_cache --out depth38_trace.json
python3 choose_depth.py
# depth_choice.json の候補タップを指定。保存済みの10・20を併用する場合はその2点だけ省略可。
python3 trace_depth.py --model 4 --points N1 N2 110 --loaded-depth 20 --cache q4_private_cache --out depth4_fields.json
python3 trace_depth.py --model 38 --points N1 N2 110 --loaded-depth 20 --cache q38_private_cache --out depth38_fields.json
python3 score_depth.py
python3 depth_metrics.py
python3 test_depth.py
~~~

N1、N2は例示用の記号。実際には固定した各候補深さを全て指定する。depth_probe.jsonには2本から選んだメタル正例5、既知の岩誤報5、壁際誤報5の固定枠が入る非公開入力。推論には読み込まない。これらだけで候補を選択し、未選択の別2本100時点を別枠で採点する。選択に使った録画と従来事前に見た10・20層の成績に由来する選択バイアスは残る。見逃し一覧は人の位置確認前である。

メタルセルの正例への類似度s、背景への類似度n、次善の非メタルへの類似度rを分けて計測する。可読性の指標は(s−n)/(1−n)、種競合はs−r。各出力に合う見本で閾値と成分を測る検査と、ブロック末の見本を固定し、入力→Attention→MLPの各出力を直接当てる検査を区別する。ブロック末の残差和を確認し、各線形射影の入力活性×出力方向の重みまで照合する。残差の寄与は、孤立セル基準に対応した固定方向p−0.75nと、ブロック末の正規化分母で算出する。層表の3種分点は調整ルールではない。residual_depth.pyは最初の確認通過点だけを観測し、問い合わせ側のAttentionまたはMLP残差を一時的に抜いた対照を出す。参照表・元重みは変更しない。

patch_depth4.pyは追加学習ではなく、単一の既知の見逃しのMLP入力とROM正負見本を用いた、Qwen3.8の決定論的な半ステップの移植。元のFC2を触らず、問い合わせの推論時だけランク1の出力差分を足す。参照表はいずれもパッチなし。別フラグで外せる。差分NPZは公開物ではない。

~~~sh
python3 patch_depth4.py --probes depth_probe.json --edit-file private_edit.npz --cache q4_private_cache --out depth4_edited.json
python3 patch_depth4.py --edit-file private_edit.npz --disable --cache q4_private_cache --out depth4_off.json
python3 depth_metrics.py --patch depth4_edited.json
~~~

fog_ds_story.pyは、すでに所有・許可されたDeSmuMEのローカル再生を同じセーブ状態で二度起動する。元ROMやセーブを改変せず、別プロセスの描画レジスタ内のEnableFogだけを変える。元MKVと同じセーブ状態は復元できないため、対照は同マップの別再生。fog_native_score.pyはこのペアを未変更の同じ画像照合に入れる。fog_depth.pyは元MKV側で同じ画素へ一定の薄いベールを加減した感度検査。こちらはエンジンのフォグ実験ではない。

evidence_depth.pyで確認PDFを出力するときは、非公開の採点ファイル・用意済み元フレーム・前後画面を使う。前後画面は注釈用で、未来を推論に使わない。adjacent_depth.pyで追加した近傍ケースは220に加えない。人の確認をまだ受けていない枠や、もともと位置ラベルに異論のあった例を、モデルの確定エラーとしては扱わない。


通常版を選べるかは、公式の固定リビジョンQwen/Qwen4-35B-A3Bに対してcompare_original4.pyで確認できる。元版のsafetensorsヘッダから範囲を求める。元版に対してFP8版のオフセットを流用しない。単体で21テンソルの例、--all-prefixを付けたときに採用する243テンソル全件をHTTP 206で検証。本文のデータはSHA-256演算後に破棄する。言語部や21〜27層・mergerのバイト比較を意味しない。
