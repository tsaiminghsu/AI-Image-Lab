# ai-companion 場景圖

由 `training/companion_scenes.py check` 產生，不要手改；要改請改程式裡的 `PLACES`／`PEOPLE` 再重跑。
本機 5060 Ti、Z-Image Turbo（Apache-2.0，可以商用）。空景 1024×1024（app 的舞台用 object-position 裁切），
人物 720×1280。圖不追蹤（`images/`），審核結果在 `review.json`。

## 空景（補 app 借用別的地方的步驟）

| id | 中文 | outing／步驟 | app 現在用的圖 | A | B | 重畫 C／D | Qwen 選 |
|---|---|---|---|---|---|---|---|
| `shopping_street_day` | 白天的商店街 | shopping.area | `nightNeonStreet` | ❌ 招牌上有亂碼字 | ✅ 沒有人；櫥窗裡的小紙條看不出字 |  | —（平手，並排比較也分不出） |
| `clothing_rack` | 服飾店衣架 | shopping.find | `bookstore` | ✅ | ✅ |  | A（平手，並排比較選 A） |
| `fitting_room` | 試衣間 | shopping.try_on | `minimalistRoom` | ✅ | ✅ |  | —（平手，並排比較也分不出） |
| `train_window` | 火車窗景 | travel.how | `parkTreesB` | ✅ 牆上小告示糊掉看不出字 | ✅ |  | —（平手，並排比較也分不出） |
| `mountain_trail` | 山間步道 | travel.first.mountain | `lakesideDock` | ✅ | ✅ |  | B（平手，並排比較選 B） |
| `old_street_day` | 白天的老街 | travel.first.old_street | `cityStreetA` | ✅ | ✅ |  | B（唯一過關） |
| `mountain_dusk` | 山上黃昏 | travel.night.mountain | `lakesideDock (dusk)` | ✅ | ✅ |  | —（平手，並排比較也分不出） |
| `old_street_lanterns` | 老街燈籠夜 | travel.night.old_street | `nightNeonStreet` | ✅ | ✅ |  | —（平手，並排比較也分不出） |
| `photo_booth` | 拍貼機內部 | photo.spot.booth | `studioWhite` | ✅ | ✅ |  | —（平手，並排比較也分不出） |
| `cafe_storefront` | 咖啡店門口 | coffee.shop | `cityStreetB` | ✅ 窗內只有燈和桌椅，沒有人 | ❌ 門上看得到 Coffee 和一排亂碼字 |  | —（沒有一張過關） |
| `museum_plaza_dusk` | 美術館外的黃昏廣場 | exhibition.after | `rooftopSunset` | ✅ | ✅ |  | B（平手，並排比較選 B） |
| `hilltop_bench` | 山頂長椅夜景 | night_view.view.secret_spot | `rooftopSunset (dusk)` | ✅ | ✅ |  | —（平手，並排比較也分不出） |

## 若曦入鏡（第一人稱，只有她一人）

| id | 中文 | outing | 對應空景 | A | B | 重畫 C／D | Qwen 選 |
|---|---|---|---|---|---|---|---|
| `ruoxi_fitting_room` | 若曦在試衣間前 | shopping | `fitting_room` | ✅ 手正常；衣架和吊牌上有很小的亂碼字，看不清 | ✅ 手正常；衣架和吊牌上有很小的亂碼字，看不清 |  | B（過關而且看到的項目較多） |
| `ruoxi_train_window` | 若曦在火車窗邊 | travel | `train_window` | ✅ | ✅ |  | —（平手，並排比較也分不出） |
| `ruoxi_old_street_lanterns` | 若曦在老街燈籠下 | travel | `old_street_lanterns` | ❌ 背景有 3-4 個路人 | ❌ 背景有 2 個路人 | C ✅ 背景只有燈籠和盆栽，沒有人；雙手正常；D ❌ 左肩後方遠處有一個模糊的深色直立形狀，可能是人影，保守淘汰 | —（平手，並排比較也分不出） |
| `ruoxi_photo_booth` | 若曦在拍貼機裡 | photo | `photo_booth` | ✅ 雙手各四指可見、拇指在下面 | ✅ 手指正常，手背稍大 |  | —（平手，並排比較也分不出） |

「Qwen 選」來自 `qwen-pick`（`qwen_pick.json`）：是非題先淘汰，平手時兩張並排、換順序問兩次，答案一致才算。
它是建議，不取代人工審核；手部、遠處的小人影、小字 Qwen 會放過。

Z-Image 沒有參考圖：這裡的若曦是同一型的人，不是 app 頭像那張臉。
