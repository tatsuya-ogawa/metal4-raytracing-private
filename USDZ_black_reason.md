# USDZ が白く表示された理由メモ

## 結論
USDZ の `baseColor` が **.float3 以外 (.color / .float4 / .texture など)** で入ってくるため、
元の実装では `baseColor` が **ゼロのまま**になり、ライティング計算で **真っ黒**になっていた。
`baseColor` を **白にフォールバック**させたことで、**白く表示**されるようになった。

## 状況整理
- USDZ だけ真っ黒
- デバッグ表示で **baseColor を unlit で描く**と白になる
- つまり **ジオメトリ/AS は当たっている**が、**素材データが取れていない**

## 原因
`Material.init(material:)` が **`.float3` のみ**対応だったため、USDZ の `baseColor` を読み取れず
`baseColor = (0,0,0)` のままになっていた。

## なぜ白くなったか
`baseColor` を **白にフォールバック**（またはデバッグで baseColor を直接表示）したことで、
`baseColor` が 0 ではなくなり、**白で見える**ようになった。

## 参考になる兆候
- `debugShowBaseColor` で白になる → **マテリアル読み取り失敗**が確定
- 通常ライティングに戻すと黒い → **ライト自体は動いているが、色が 0**

## 今後の本対応（必要なら）
- `baseColor` の型を **`.color` / `.float4` / `.float` / `.texture`** まで拾う
- **baseColorTexture + UV** をサンプリングして使う
