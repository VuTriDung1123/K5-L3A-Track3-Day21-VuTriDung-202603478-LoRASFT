# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Trong mode `decision`, toàn bộ system prompt (quy tắc + tool schema), câu hỏi của người dùng, các lượt gọi tool trước đó, các khối `<tool_response>` và cả phần mở đầu `<|im_start|>assistant\n<think>\n\n</think>\n\n` đều bị loại khỏi loss (gán nhãn `-100`), chỉ còn đúng 37/1194 token (3.1%) là quyết định cuối `<tool_call>…</tool_call><|im_end|>`. Các khối `<tool_response>` tuyệt đối không được tính loss vì đó là dữ liệu do môi trường/database trả về chứ không phải phát ngôn của model; nếu tính loss lên chúng thì ta đang dạy model tự bịa (hallucinate) kết quả tool thay vì chờ quan sát thật. Ngoài ra, nếu dùng mode `everything` (1194/1194 token mang loss), phần lớn gradient sẽ bị loãng vào việc học thuộc lòng system prompt, schema và kết quả database, khiến model học kém quyết định tool-call và dễ sinh thừa observation giả. Cuối cùng, việc tách mỗi quyết định thành một dòng đảm bảo prompt lúc inference luôn là prefix chính xác của chuỗi training (`True`), tránh lỗi lệch template `<think>\n\n</think>` ở các lượt giữa khi render nguyên trajectory (chỉ 1/4 lượt khớp prefix).
