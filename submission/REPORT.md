# LAB 21 · Báo cáo (1 trang)

Nhóm: Vũ Trí Dũng (cá nhân) · Máy: GPU local (NVIDIA GeForce RTX 5050 Laptop 8GB, bf16) · Adapter: live do nhóm train (`adapters/n21-lora`)
Đường: LogiX (dữ liệu và benchmark mặc định) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3A-Track3-Day21-VuTriDung-202603478-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: đang chờ cập nhật link Google Drive / Hugging Face (file cục bộ: `adapters/n21-lora`, `out/n21-f16.gguf`, `out/n21-Q8_0.gguf`, `out/n21-Q4_K_M.gguf`) · Công cụ AI đã dùng: Antigravity (Gemini) để hỗ trợ debug môi trường Windows/CUDA/proxy, viết script chạy bonus và rà soát trình bày; toàn bộ thí nghiệm và số liệu đều chạy live từ `results/`

## 1 · Mask audit
Trên mẫu `A-0002` (decision 3/4), mode `decision` chỉ tính loss trên đúng **37 / 1194 token (3.1%)** là quyết định cuối `<tool_call>…</tool_call><|im_end|>`, còn toàn bộ system prompt, câu hỏi người dùng, các lượt trước và các khối `<tool_response>` đều bị loại (`-100`, `tool_results_supervised = False`). Tool result bắt buộc phải loại khỏi loss vì đó là quan sát từ database chứ không phải lời của model; tính loss lên chúng (như mode `everything`: 1194/1194 token) sẽ làm loãng gradient và dạy model tự bịa kết quả tool. Việc tách mỗi quyết định một dòng đảm bảo prompt inference là prefix của chuỗi train (`prompt_alignment_ok = True`), tránh lệch khối `<think>\n\n</think>` ở các lượt giữa khi render nguyên trajectory (chỉ 1/4 lượt khớp prefix).

## 2 · Train
Config: `r = 16`, `α = 32`, `dropout = 0.05`, `target_modules = all-linear` (10,092,544 / 606,142,464 tham số = 1.67%), `lr = 2e-4` (cosine, warmup 10 steps), `epochs = 1.0`, `batch_size = 1` × `grad_accum = 8` (`effective_batch = 8`, `seed = 21`) · rows: **1,040** (từ 1,058 trajectory → 782 PASS → 727 sau khử trùng, tách theo `task_id` với 0 task dev rò rỉ, supervised share 3.1% trên 1,118,648 token) · thời gian: **21.2 phút** (130 steps, trên RTX 5050 `bf16`, sau khi đã chạy smoke 32 dòng trong 1.1 phút).
Training loss giảm đều từ `0.6812` (step 5) xuống `0.0037` (step 130, `train_loss` trung bình `0.0636`), nhưng loss thấp chỉ cho thấy adapter khớp tốt với tập train chứ không chứng minh model tổng quát hoá được trên dev hay giữ đúng ràng buộc trạng thái DB — chỉ có đánh giá end-to-end ở bước 3 mới trả lời được điều đó.

## 3 · Base vs adapted trên cùng dev task IDs (60 dev tasks/contract, k = 3)

| | prompt | pass^1 | pass^k | format | prompt tok/call | tokens / solved | label |
|---|---|---|---|---|---|---|---|
| base (zero) | zero | 0.12 | 0.07 | 1.00 | 946 | 14724 | live |
| base (prompt tốt nhất) | few | 0.28 | 0.27 | 1.00 | 1916 | 13769 | live |
| adapted | zero | 1.00 | 1.00 | 1.00 | 1056 | 3396 | live |
| regression: contract còn lại (`sql`) | base `few` → adapted `few` | 0.31 → 0.38 | 0.17 → 0.28 | 0.68 → 0.94 | 471 → 471 | 1622 → 1334 | live |

*(Số chính xác trong `results/compare.json`: `base_best = 0.2667`, `adapted = 1.0`, `regression`: `0.1667 → 0.2833`, `delta = +0.1166`.)*

Kết luận: LoRA SFT trên contract `tool` thắng áp đảo baseline mạnh nhất của base (`few`-shot): `pass^3` tăng từ **0.27** lên **1.00** (180/180 lượt PASS trên toàn bộ 60 dev task), đồng thời giảm chi phí từ **13,769** xuống **3,396** token/task giải được (tiết kiệm **4.05×** nhờ bỏ được 4 ví dụ khỏi system prompt và không tốn token cho các lượt hỏng). Trên contract `sql` không được train, không xảy ra suy giảm năng lực mà `pass^3` còn tăng từ **0.17** lên **0.28** (`+0.1166`), chủ yếu nhờ khả năng tuân thủ đúng format khối ```` ```sql ```` tăng từ `0.68` lên `0.94`.

## 4 · Export (30 dev tasks đầu của `tool`, k = 3, `llama.cpp b12977`)

| file | MB | pass^1 | pass^k | format |
|---|---|---|---|---|
| trước export (HF · cùng 30 task) | — | 1.00 | 1.00 | 1.00 |
| `n21-f16.gguf` | 1198.2 | 1.00 | 1.00 | 1.00 |
| `n21-Q8_0.gguf` | 639.4 | 1.00 | 1.00 | 1.00 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.98 | 0.93 | 1.00 |

File GGUF mang đầy đủ chat template bên trong (`template_in_gguf = true`, 4,168 ký tự) và đánh giá trên cùng tập 30 `task_ids` (`same_task_ids = true`). Bản `f16` và `Q8_0` (giảm gần 2× dung lượng) giữ nguyên **1.00** `pass^3` không mất điểm; bản `Q4_K_M` (giảm 3× dung lượng) giữ `format = 1.00` nhưng giảm nhẹ `pass^3` xuống **0.93** (`0.9333`, `pass^1 = 0.9778`) do nhiễu lượng tử hoá 4-bit làm hỏng một vài lượt, chứng tỏ việc chạy lại dev slice sau export là bắt buộc.

## 5 · Điều chúng tôi chưa chắc
Phép đo dùng một seed huấn luyện (`seed = 21`), `k = 3` lượt lấy mẫu (`temperature = 0.7`), tập dev synthetic của LogiX-VN (60 task/contract ở bước 3; lát cắt 30 task ở bước 4), và kiểm chứng regression mới chỉ đo trên contract `sql` trong cùng domain LogiX-VN chứ chưa đo trên các tác vụ tổng quát ngoài domain (như suy luận đa bước, toán hoặc hội thoại mở). Ngoài ra, bước 3 chạy bằng `HFBackend` (`bf16` trên RTX 5050) còn bước 4 chạy qua `llama-server --jinja` (Vulkan) nên chênh lệch nhỏ về sampling/backend có thể ảnh hưởng ở các biên nhạy cảm như `Q4_K_M`.

## 6 · Bonus · Thử nghiệm Export với `--no-template-kwargs` (+2đ)

Chạy lại đúng 3 file GGUF ở bước 4 trên cùng 30 dev tasks (`k = 3`) nhưng **không** gửi `chat_template_kwargs={"enable_thinking": false}` (`results/bonus/export_no_kwargs.json`):

| file | pass^k (có `enable_thinking=false`) | pass^k (`--no-template-kwargs`) | pass^1 (`--no-template-kwargs`) | format | tok/solved | lỗi nhiều nhất |
|---|---|---|---|---|---|---|
| `n21-f16.gguf` | 1.00 | 0.30 | 0.39 | 0.87 | 4427 | 47/90 "không có câu trả lời cuối" |
| `n21-Q8_0.gguf` | 1.00 | 0.23 | 0.38 | 0.84 | 4374 | 46/90 "không có câu trả lời cuối" |
| `n21-Q4_K_M.gguf` | 0.93 | 0.20 | 0.33 | 0.84 | 5656 | 50/90 "không có câu trả lời cuối" |

**Giải thích:** Khi bỏ `enable_thinking=false`, `llama-server --jinja` dùng mặc định của template Qwen3 trong GGUF (chế độ thinking), làm mất khối `<think>\n\n</think>\n\n` rỗng ở cuối prompt mà adapter đã được train phía sau. Sự lệch prefix giữa training và inference khiến model tự sinh khối `<think>...</think>` dài (đụng trần `max_new_tokens=160` trước khi kịp gọi tool hoặc xuất câu trả lời cuối → 46–50/90 lượt không có câu trả lời cuối), kéo `pass^3` rớt thảm từ `0.93–1.00` xuống chỉ còn `0.20–0.30` và làm tăng chi phí token/task giải được lên `4,374–5,656`.
