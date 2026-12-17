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

