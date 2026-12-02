# ComfyUI-AnimeSegParts

anime-seg（suzukimain/AnimeSeg、Mask2Former版）をComfyUIから使うための薄いノードです。
画像の全ピクセルを部位（髪・肌・顔・目・服・小物など12クラス）に塗り分け、部位ごとのマスクを出します。

## 入れ方

1. このフォルダ（ComfyUI-AnimeSegParts）を ComfyUI の custom_nodes にコピーする
2. ComfyUI-Manager の「Install PIP packages」で `anime_seg` を入れる（requirements.txt にも記載）
3. ComfyUI を再起動する
4. 初回実行時にモデルが Hugging Face（suzukimain/AnimeSeg）から自動で落ちてくる

## ノード: Anime Seg Parts (part masks)

- 入力: image（IMAGE）、device（cuda / cpu）
- 出力:
  - part_map: 色分けした部位マップ（IMAGE）
  - hair / skin_all（顔+肌）/ face / skin / eyes（左右合算）/ clothes / accessory: 各部位の MASK

## 注意

- 部位の分類はクラス単位です。「誰の髪か」の人物分けはしません（人物分けは AdvancedAnimeSeg 等と組み合わせる）
- モデルの読み込みは初回だけ時間がかかります（2回目以降はキャッシュ）
