# TropicalSched: học điều phối FJSSP đa ràng buộc trên đại số (max, +)

*Proposal nghiên cứu, bản 1.0, 03/12/2026. Mục tiêu: kiến trúc đối trọng trực tiếp với SchedFormer (NeurIPS 2026), lấy hình học và đại số nhiệt đới làm trung tâm.*

## 0. Tóm tắt

SchedFormer gom mọi ràng buộc FJSSP (release R, setup S, maintenance M, transportation T) vào hai đại lượng EST/EFT trên mỗi cặp Operation–Machine, rồi xử lý bằng các khối Transformer softmax. Nhận xét gốc của proposal này: công thức EST của SchedFormer (Eq. 10 phụ lục) là một biểu thức (max, +), và với quyết định đầy đủ thì makespan là độ dài đường dài nhất trên một đồ thị ràng buộc, tức một **đa thức nhiệt đới** của các tham số. SchedFormer dùng cấu trúc này nhưng chỉ ở mức một bước (myopic) và để mạng Euclidean/softmax tự xấp xỉ phần còn lại.

**TropicalSched** đặt ba thành phần trên cùng đại số này: (1) **TSR**, biểu diễn trạng thái bằng đồ thị ràng buộc có trọng số cạnh cùng head/tail/slack/ΔLB chính xác; (2) **TDA**, attention soft-tropical hai cực (max-plus và min-plus) theo từng đồ thị trong 4 đồ thị của SchedFormer, với edge đi vào bằng phép nhân nhiệt đới và bias quan hệ theo chuỗi job (dạng đóng); (3) huấn luyện bằng ASIL kèm lịch nhiệt độ τ → 0 (giới hạn Maslov). Phần lý thuyết gồm 5 kết quả chứng minh được và được phát biểu thận trọng. Thực nghiệm giữ nguyên giao thức SchedFormer và bổ sung baseline bắt buộc **SchedFormer + head/tail/slack** để tách bạch đóng góp của feature và của kiến trúc.

## 1. Động cơ

### 1.1 Quan sát cấu trúc

Với ràng buộc dạng độ trễ, thời điểm bắt đầu của một operation là max của các thời điểm sẵn sàng cộng độ trễ. Đó là phép (max, +), nền tảng cổ điển của hệ sự kiện rời rạc (Cuninghame-Green; Baccelli, Cohen, Olsder, Quadrat; Heidergott et al.). Thuật toán đường găng (CPM) cũng là longest-path trên DAG. Cộng đồng NCO cho scheduling hiện biểu diễn thông tin này bằng embedding Euclidean và softmax attention, không dùng cấu trúc đại số đó một cách tường minh.

### 1.2 Các điểm yếu có bằng chứng trong SchedFormer

| # | Điểm yếu | Bằng chứng trong paper |
| --- | --- | --- |
| W1 | EST chỉ nhìn một bước | Phụ lục B.1 tự thừa nhận EST là đại lượng myopic, hệ quả xa phải do policy tự học |
| W2 | Chuyển giao yếu khi biến thể có S và M | SF(1V) kém SF(16V) khoảng 4.5–5.5% ở FJSSP-SM, ST, SMT, RSM, RSMT (Bảng 1); SF(4V) vẫn kém 2.9% ở SMT 20×10 |
| W3 | Chi phí tăng nhanh theo kích thước | Bảng 11: 100×20 mất 19.72s so với 12.25s của ReSched (khoảng 1.6 lần); mục D.4 tự nêu cần pruning |
| W4 | Còn xa nghiệm tốt nhất trên benchmark thật | Hurink edata gap khoảng 9.4–10.3%, rdata khoảng 7.7–8.0% (Bảng 14); TA 15×15 gap 17.5% so với 13.8% của SLIM (Bảng 16) |
| W5 | Không có tín hiệu về tranh chấp tài nguyên và đường găng | Phụ lục B.6 phê bình reward dựa trên lower bound vì bỏ qua tranh chấp; chính state cũng không chứa head/tail |
| W6 | Chỉ ràng buộc dạng độ trễ, chỉ makespan, chỉ tĩnh | Mục 6 (Limitations) |

**Giả thuyết trung tâm:** W1, W2, W4 có liên quan đến việc thiếu thông tin nhìn xa chính xác trên đồ thị ràng buộc. Giả thuyết này **chưa được kiểm chứng**; thí nghiệm E0 sẽ kiểm tra nó trước khi cam kết hướng đi.

### 1.3 Câu hỏi nghiên cứu

- **RQ1:** Biểu diễn trạng thái bằng đồ thị ràng buộc cùng head/tail/slack chính xác có cải thiện chất lượng và tính chuyển giao so với USR không?
- **RQ2:** Attention soft-tropical (aggregation max/min-plus, edge cộng) có tốt hơn EE-MHCA softmax khi giữ nguyên feature không?
- **RQ3:** Mô hình có zero-shot tốt hơn tới ràng buộc chưa từng thấy (time-lag, đổi quy tắc EST) và tới distribution shift không?
- **RQ4:** Cấu trúc đồ thị tường minh có cho phép pruning có cơ sở để giảm chi phí ở kích thước lớn không?

## 2. Vị trí novelty

### 2.1 Những gì đã có (không được claim)

- Góc nhìn max-plus cho scheduling và disjunctive graph: cổ điển (Roy–Sussmann, Balas, Baccelli et al.).
- Hình học nhiệt đới của mạng ReLU: Zhang, Naitzat, Lim 2018; Maragos et al. 2021.
- Tropical Attention (Hashemi et al., NeurIPS 2025): score bằng −khoảng cách Hilbert xạ ảnh giữa q và k, gộp max-plus, có chứng minh chồng MHTA mô phỏng đệ quy Bellman max-plus (Định lý C.4, C.5); thử nghiệm giám sát trên bài toán thuật toán quy mô nhỏ (1 lớp, 2 đầu, width 64), không có cạnh trọng số hay RL. Định lý lan truyền của ta chỉ là bản có edge của kết quả này.
- Max-aggregation hợp với quy hoạch động: Xu et al. 2020, Veličković & Blundell 2021; Dudzik & Veličković 2022 (GNN là lập trình động); Bacciu et al. 2023 (góc nhìn nhiệt đới cho GNN).
- Cộng edge feature vào q/k/v: MatNet, EiA, và chính EE-MHCA của SchedFormer.

### 2.2 Đóng góp dự kiến và mức độ mới

| ID | Đóng góp | Mức mới | Rủi ro bị phản biện |
| --- | --- | --- | --- |
| N1 | Phát biểu đại số cho FJSSP đa ràng buộc (kể cả maintenance theo đếm vị trí): C\_max là đa thức nhiệt đới, C\* là hàm min-max đơn điệu, thuần nhất bậc 1, tịnh tiến-tương đẳng; ràng buộc mới = loại cạnh mới | Thấp–trung bình (longest-path là đa thức nhiệt đới là kiến thức đã có, kể cả parametric shortest path của Joswig–Schröter; phần mới là cách mã hóa ràng buộc và áp dụng cho khung học đa tác vụ) | Bị coi là hiển nhiên; cần nêu hệ quả dùng được (Hệ quả 1.2, phân tích shift) |
| N2 | TSR: đồ thị ràng buộc, head/tail/slack/ΔLB chính xác như một phần của state học | Trung bình | Baseline SF + head/tail/slack có thể ăn phần lớn cải thiện |
| N3 | TDA: attention soft-tropical hai cực theo từng đồ thị, edge nhân nhiệt đới, bias quan hệ theo chuỗi job | Trung bình–cao (mở rộng Tropical Attention của Hashemi et al. sang đồ thị có trọng số cạnh và imitation/RL cho scheduling; khác biệt phải chứng minh bằng ablation với MHTA nguyên bản) | Bị coi là max thay softmax; cần ablation tách bạch |
| N4 | Zero-shot sang ràng buộc mới (time-lag, Eq. 12–14 đổi quy tắc) chỉ bằng thêm loại cạnh | Trung bình–cao nếu kết quả mạnh | Phụ thuộc thực nghiệm |
| N5 | Pruning dựa trên slack và khoảng cách đồ thị | Phụ, tùy chọn | Cần chứng minh không mất chất lượng |

**Thông điệp chính trực:** novelty nằm ở sự kết hợp: mở rộng Tropical Attention (Hashemi et al.) từ đầu vào chuỗi/tập sang đồ thị có trọng số cạnh, học bằng imitation cho scheduling đa ràng buộc, và chứng minh nó hữu ích bằng ablation với MHTA nguyên bản; không phải ở từng mảnh riêng lẻ.

## 3. Phương pháp

### 3.1 Ký hiệu

Bán vòng max-plus: ℝ\_max = ℝ ∪ {−∞}, a ⊕ b = max(a, b), a ⊗ b = a + b. Tích ma trận: (A ⊗ x)\_i = max\_j (A\_ij + x\_j). Soft-tropical: LSE\_τ(z) = τ log Σ\_j exp(z\_j / τ), và soft-min là −LSE\_τ(−z). Mọi thời gian được chia cho max PT của instance như SchedFormer (thang đơn vị ≈ 1).

Quyết định đầy đủ σ = (μ, π): μ gán mỗi operation O cho một máy μ(O) ∈ M\_O; π\_m là thứ tự toàn phần các operation trên máy m. pos(O) là vị trí của O trong π\_{μ(O)}. Tham số θ gồm PT, ST, TT, MD, RT (và thời điểm sẵn sàng ban đầu b\_m của máy, bằng 0 trong paper).

### 3.2 Đồ thị ràng buộc G\_σ

Đỉnh: các operation, nguồn s và đích t. Cung (P → O) với trọng số w, biểu diễn ràng buộc S\_O ≥ S\_P + w:

| Loại cung | Trọng số | Ràng buộc/biến thể |
| --- | --- | --- |
| Job (P = O\_{i−1,j}) | PT\_P + TT\_{μ(P) μ(O)} | precedence, T |
| Máy (P liền trước O trên máy m) | PT\_P + MD\_m · 1\[pos(P) ≡ 0 mod MI\_m\] + ST\_{P,O,m} | S, M (phụ thuộc vị trí trong π, nên cố định khi σ cố định) |
| Nguồn → thao tác đầu của job j | RT\_j | R |
| Nguồn → thao tác đầu trên máy m | b\_m | máy sẵn sàng |
| O → đích | PT\_O | makespan |

Simulator của SchedFormer gán start time sớm nhất theo Eq. 10, do đó lịch nó tạo ra đúng bằng nghiệm longest-path từ s trong G\_σ (chỉ chèn cuối chuỗi máy, không lấp khoảng trống).

**Các biến thể quy tắc EST trong paper vẫn nằm trong khung này:** Eq. 12 (setup sau khi cả operation và máy sẵn sàng): cộng ST vào cả cung job và cung máy vì max(a, b) + ST = max(a + ST, b + ST). Eq. 13 (maintenance song song setup): max(MD, ST) tương ứng hai cung song song. Eq. 14 (time-lag d): cộng d vào trọng số cung job.

### 3.3 TSR: biểu diễn trạng thái

Tại bước t, G\_t là đồ thị gồm các cung đã quyết (job và các cung máy giữa operation đã xếp). Với operation chưa xếp ta dùng cận dưới hợp lệ: `p_i = min_m PT_ijm`, TT và ST lấy cận 0. Vì operation chưa xếp chưa có cung máy và thời điểm của operation đã xếp đã cố định, các đại lượng dưới đây có dạng đóng (cộng dồn min PT dọc chuỗi job), không cần duyệt đồ thị.

- **Head r\_i:** thời điểm bắt đầu sớm nhất của i. Đã xếp: S\_i thực. Chưa xếp: operation kế tiếp của job có `r = C` của operation trước (RT\_j nếu chưa xếp operation nào), các operation sau cộng dồn min PT của những operation đứng giữa. Đây là bản LB₀ (không xét máy); bản có xét máy (thay C bằng max của C và min AT⁺ của máy khả dụng, với `AT⁺_m = AT_m + MD_m·1[N_m = MI_m]`) chỉ là feature tùy chọn.
- **Tail q\_i:** tổng min PT (cộng time-lag nếu có) của các operation sau i trong cùng job; không phụ thuộc trạng thái nên tính trước bằng tổng hậu tố.
- **LB₀ tại bước t:** `max( max C đã xếp, max_i (r_i + p_i + q_i) )` là cận dưới hiện tại của makespan; **slack:** `slack_i = LB₀ − (r_i + p_i + q_i) ≥ 0`, bằng 0 trên đường găng. Mọi operation chưa xếp của một job nằm trên cùng một đường nên slack là đại lượng theo job.
- **ΔLB:** `ΔLB_ijm = max(0, EFT_ijm + q_i − LB₀)` là mức tăng cận dưới nếu chọn (i, m). Đại lượng này chính xác cho LB₀ (Mệnh đề 5); với cận dưới có xét máy nó chỉ là cận dưới của mức tăng. Nó cho một bước nhìn xa có tính đến phần còn lại của job.

Feature: operation f\_O ∈ ℝ⁵ (2 feature gốc + r, q, slack), machine f\_M ∈ ℝ⁴ (giữ nguyên), cặp O–M f\_e ∈ ℝ⁴ = \[EST, PT, EFT, ΔLB\]. Thời gian re-anchor theo thời điểm mô phỏng hiện tại T^t và chuẩn hóa bằng max PT. 4 đồ thị G\_M2O, G\_O2M, G\_O2O, G\_M2M giữ nguyên như SchedFormer.

**Chi phí tính:** r, q, slack, LB₀ và ΔLB đều tính được trong O(1) mỗi operation bằng cộng dồn min PT, không cần duyệt DAG, nên chi phí không đáng kể so với forward Transformer. Longest-path đầy đủ trên G\_σ chỉ cần cho kiểm thử (Định lý 1) và cho các mở rộng ngoài dispatch (chèn lấp khoảng trống, cải thiện lặp).

**Ràng buộc mới** (ví dụ time-lag) chỉ thêm một loại cung với trọng số tương ứng vào bộ tính EST/LB và không đổi đầu vào mạng (vẫn là EST, r, q, slack, ΔLB). Đó là cơ chế zero-shot của phương pháp.

### 3.4 TDA: Tropical Disjunctive Attention

Giữ cấu trúc SchedFormer: L = 2 lớp, mỗi lớp CAB(G\_M2O), CAB(G\_O2M) rồi SAB(G\_O2O), SAB(G\_M2M), Pre-Norm, edge cập nhật theo Eq. 3 (residual fusion). Thay phần tính điểm và gộp.

**Điểm (CAB, đầu h, operation i, máy m):**

`s_im^h = LSE_τh over channels d of ( q_i^h[d] + k_m^h[d] + k_im^h[d] )`

Đây là tích trong nhiệt đới mềm: cộng thay vì nhân, edge đi vào bằng phép nhân nhiệt đới (cộng).

**Gộp, với cực σ\_h ∈ {+1, −1}:**

`o_i^h[c] = σ_h · LSE_τh over m∈M_i of ( σ_h · ( s_im^h + v_m^h[c] + v_im^h[c] ) )`

σ = +1 là max-plus (độ sẵn sàng, ràng buộc thời gian, kiểu đường dài nhất). σ = −1 là min-plus (chọn máy tốt nhất, kiểu EFT nhỏ nhất). Một nửa số đầu mỗi cực (siêu tham số, được ablate). Không chuẩn hóa hàng như softmax; mất mát này được bù bởi Pre-Norm ở đầu vào.

**Trộn Euclid:** Concat các đầu → W\_f → cộng residual → SwiGLU như SchedFormer. Do đó mô hình là **lai**: lõi tropical, trộn kênh Euclid (một biến thể ablate thay bằng trộn max-plus).

**SAB cho G\_O2O:** gộp max-plus (σ = +1) trong cùng job, và **bias quan hệ** `b_ii' = φ(d_G(i, i'), slack_i, slack_i')`, với `d_G(i, i')` là khoảng cách dọc chuỗi job giữa hai operation chưa xếp (tổng min PT ở giữa; φ là MLP nhỏ trên giá trị đã chuẩn hóa). Trong cách xây lịch kiểu dispatch, operation chưa xếp chưa có cung máy, nên bias này mang thông tin kiểu MWKR chứ không mang tranh chấp tài nguyên; thông tin tranh chấp nằm ở feature cạnh (EST, ΔLB) và khối G\_M2M. Kỳ vọng đóng góp nhỏ, giữ làm ablation. Bias được cộng vào `s_ii'`. Phiên bản có RoPE đặt song song để ablate. **SAB cho G\_M2M:** hai cực, không bias vị trí.

**Lịch nhiệt độ:** τ\_h(t) = m\_h · τ(t), m\_h ∈ {0.5, 1, 2, 4} theo đầu, τ(t) = τ₀ (τ\_end/τ₀)^{min(t/(0.8E), 1)}, τ₀ = 1.0, τ\_end = 0.05 (thang thời gian đã chuẩn hóa). Khi suy luận dùng τ\_end; ablate với hard max (τ → 0).

**Gradient:** ∂/∂v\_j của LSE\_τ(s + v) là softmax((s + v)/τ), nghĩa là backward có dạng trọng số attention còn forward là tổng nhiệt đới. Với τ nhỏ, gradient thưa; lịch anneal và τ\_end > 0 cố ý giữ gradient khác 0.

**Biến thể tùy chọn (không phải mặc định):**

- *Equivariant time-stream:* kênh thời gian không qua norm, giá trị v^time = h^time + bias theo kênh, điểm chỉ tính từ kênh bất biến và edge tương đối. Khi đó đầu ra kênh thời gian tịnh tiến-tương đẳng (Mệnh đề 3b), và đầu đọc dùng h^time trừ soft-min trên ứng viên (phép chiếu xạ ảnh nhiệt đới, neo theo min chứ không theo max).
- *Recurrent TDA:* K lần lặp với trọng số dùng chung để tăng độ sâu lan truyền mà không tăng tham số.
- *Hilbert bias:* d\_trop(u, v) = max\_i(u\_i − v\_i) − min\_i(u\_i − v\_i) giữa embedding, để so với bias lấy từ đồ thị.

### 3.5 Decision head

Mặc định: MLP 2 lớp ẩn 256, SiLU như SchedFormer trên Concat(Norm(h\_O), Norm(h\_M), f\_e), mask theo A\_t. Biến thể: head hữu tỉ nhiệt đới u = soft(W⁺ ⊗ z) − soft(W⁻ ⊗ z) (hiệu hai ánh xạ tropical tuyến tính, cho phép đánh đổi không đơn điệu). Lưu ý: **không dùng −∞ cho maintenance hay release**, vì đó là độ trễ hữu hạn; −∞ chỉ dành cho cặp O–M không hợp lệ (đã xử lý bằng A\_t).

### 3.6 Huấn luyện

ASIL không đổi: G = 128 rollout, chọn nghiệm tốt nhất làm pseudo-label, cross-entropy có trọng số advantage chuẩn hóa. Hyperparameter như paper: E = 4000, B = 50, AdamW (0.9, 0.95), weight decay 0.1, lr 3e-4 với warmup 0.1E rồi giảm tuyến tính, train trên 10×5 và 16 biến thể (16V), 4 biến thể đơn (4V), classic (1V). Thêm duy nhất lịch τ. Ngân sách tham số được ghi và khớp với SchedFormer; có thêm một SchedFormer phình tham số để loại giải thích do kích thước.

### 3.7 Độ phức tạp

CAB: số cạnh |E| = Σ|M\_ij| tensor \[E, H, d\_h\], cùng bậc bộ nhớ với EE-MHCA. SAB: O2O trong từng job (|J|·n\_j²), M2M (|M|²), cùng bậc với SchedFormer. Điểm khác: LSE trên tensor broadcast không dùng được tensor core nên hằng số lớn hơn (dự kiến 1.2–2 lần thời gian). Giảm chi phí chủ yếu đến từ pruning (N5): mỗi job chỉ giữ w operation kế tiếp và các operation có slack ≤ s\_max.

## 4. Lý thuyết

**Định nghĩa.** Với σ khả thi, S\*(σ; θ) là nghiệm longest-path từ s trong G\_σ, C\_max(σ; θ) = longest path s → t.

### Định lý 1 (khả biểu diễn nhiệt đới)

(a) C\_max(σ; θ) = max\_p ⟨n\_p, θ⟩ với p chạy trên mọi đường s → t và n\_p ∈ ℕ^D đếm số lần mỗi tham số xuất hiện trên p. Do đó nó là một đa thức nhiệt đới (hệ số bằng 0) theo θ. (b) C\_max đơn điệu không giảm theo mọi tham số, lồi từng khúc, và thuần nhất bậc 1: C\_max(σ; λθ) = λ C\_max(σ; θ) với λ ≥ 0. (c) Tịnh tiến-tương đẳng: nếu cộng c vào mọi tham số thời điểm (RT\_j và b\_m), C\_max tăng đúng c.

*Chứng minh.* Mỗi trọng số cung là tổ hợp tuyến tính nguyên không âm của tham số (§3.2), và maintenance chỉ phụ thuộc pos(P), cố định khi σ cố định. Theo thứ tự tô-pô, `S*_O = max_{P→O}(S*_P + w_PO)` và `S*_s = 0`, nên bằng quy nạp `S*_O` là max trọng số các đường s → O. Khi đó `C_max = max_O(S*_O + PT_O)` là max trọng số các đường s → t, đây là (a). (b): tổng các số không âm đơn điệu, max bảo toàn đơn điệu và tính lồi; thuần nhất vì không có hằng số. (c): mọi đường bắt đầu bằng một cung nguồn có trọng số RT\_j hoặc b\_m với số mũ đúng 1, nên mọi đường tăng đúng c. ∎

**Hệ quả 1.1 (hàm mục tiêu tối ưu).** C\*(θ) = min\_σ C\_max(σ; θ) là hàm min-max-plus, đơn điệu, thuần nhất bậc 1 và tịnh tiến-tương đẳng. Chú ý: **không** phải đa thức nhiệt đới thuần; việc *chọn* monomial (σ) là phần NP-khó mà policy phải học. Đây là phát biểu thay cho ý ‘FJSSP đẳng cấu với đa diện nhiệt đới’, vốn sai.

**Hệ quả 1.2 (cận cho distribution shift).** Với κ ≥ 1, nếu mọi tham số bị nới thang bởi hệ số ≤ κ (θ\_κ ≤ κθ theo từng thành phần), thì C\*(θ) ≤ C\*(θ\_κ) ≤ κ C\*(θ) (cần θ\_κ ≥ θ). Dùng cho thiết kế và đọc kết quả shift 1.5×/2×: một policy tốt không nên suy biến hơn hệ số κ so với tối ưu. Đây là cận kiểm tra, không chứng minh độ bền của mô hình.

**Hệ quả 1.3 (phạm vi).** Mọi ràng buộc có dạng S\_O ≥ S\_P + w với w là tổ hợp không âm của tham số (kể cả Eq. 12–14) đều thuộc khung. Ngoài phạm vi: lịch ngừng máy theo khung giờ (time windows), deadline cứng (cung âm có thể gây vô nghiệm), mục tiêu không phải makespan (tardiness chỉ một phần).

### Định lý 2 (lan truyền chính xác)

Cho DAG với ma trận trọng số A (A\_ij = trọng số cung j → i, bằng −∞ nếu không có cung) và vector nguồn b. Đặt h⁰ = b, h^l = (A ⊗ h^{l−1}) ⊕ b. Khi đó h^l\_i là trọng số đường dài nhất tới i trong số các đường có tối đa l cung. Nếu mọi đường có tối đa D cung thì h^D = S\*. Với tail thay A bằng Aᵀ.

*Chứng minh.* Quy nạp theo l: h^l\_i = max(b\_i, max\_j(A\_ij + h^{l−1}\_j)); mọi đường tối đa l cung là đường tối đa l−1 cung tới một tiền bối j cộng cung (j, i). ∎

**Mệnh đề 2b (TDA biểu diễn được).** Với một đầu, σ = +1, τ → 0, q = k = 0, edge e\_ij = A\_ij, mask theo kề và một nút nguồn ảo chứa b, đầu ra TDA là (A ⊗ h) ⊕ b. Nói cách khác, một lớp TDA cứng thực hiện đúng một bước lan truyền max-plus.

**Nhận xét 2c (đối chiếu softmax).** Softmax attention cho tổ hợp lồi của các (v\_j + e\_ij), nghĩa là chỉ bằng max khi mọi ứng viên bằng nhau; xấp xỉ max cần norm trọng số tăng cỡ log(n)/khoảng cách giữa ứng viên tốt nhất và nhì. Đây là biểu diễn được, **không** phải bảo đảm học được. Nó cũng nhắc rằng L = 2 lớp không đủ để lan truyền đường dài chính xác, nên đường găng chính xác lấy từ simulator (TSR) và TDA học phần còn lại (thứ tự chưa chọn).

### Mệnh đề 3 (bất biến tịnh tiến)

(a) Nếu mọi feature là hàm của hiệu giữa các mốc thời gian và T^t (T^t tịnh tiến-tương đẳng: trong code thật nó là min của max(candidate\_free\_time, mch\_free\_time) trên các cặp hợp lệ, chưa cộng trans và setup) thì logit π(·|s) bất biến khi cộng hằng số vào mọi mốc tuyệt đối. Hiển nhiên theo cấu trúc; SchedFormer đã đạt được bằng re-anchor thủ công (Phụ lục B.2). (b) Trong biến thể equivariant time-stream (§3.4), LSE\_τ(x + c) = LSE\_τ(x) + c nên đầu ra kênh thời gian tịnh tiến-tương đẳng, và đầu đọc chiếu xạ ảnh bất biến. Đóng góp thật của (b): bất biến đến từ cấu trúc chứ không phụ thuộc lựa chọn điểm neo. **Không có bất biến co giãn**; co giãn vẫn dựa vào chia cho max PT.

### Mệnh đề 4 (dequantization có kiểm soát)

với z ∈ ℝⁿ: max z ≤ LSE\_τ(z) ≤ max z + τ log n. Cả max-plus và LSE\_τ (với trọng số cộng cố định) đều 1-Lipschitz theo chuẩn ℓ∞. Do đó, với bộ truyền tropical-tuyến-tính gồm L lớp, độ lệch giữa phiên bản mềm và cứng tối đa L · τ · log n\_max.

*Chứng minh.* Cận trên-dưới: số hạng lớn nhất đóng góp ít nhất 1 và n số hạng đóng góp tối đa n. 1-Lipschitz: dịch mọi z\_j tối đa ε làm LSE thay đổi tối đa ε. Quy nạp theo lớp. ∎ (Lưu ý: kết quả áp dụng cho đường lan truyền tropical với trọng số cố định, không cho toàn bộ mạng có Euclid mixing.)

### Mệnh đề 5 (ΔLB chính xác cho LB₀)

Đặt `LB₀_t = max( max C đã xếp, max_i (r_i + p_i + q_i) )`, trong đó r\_i của operation chưa xếp chỉ dùng completion của operation trước trong job (không xét máy). Nếu chọn (i, m) thì `LB₀_{t+1} = max(LB₀_t, EFT_ijm + q_i)`. Với cận dưới có xét máy (r dùng min AT⁺ của các máy khả dụng), chỉ có `LB_{t+1} ≥ max(LB_t, EFT_ijm + q_i)`.

*Chứng minh.* Với LB₀ chỉ các đường qua i bị thay đổi, vì operation chưa xếp chưa có cung máy và LB₀ không xét máy. Đường qua i trước đó có giá trị `r_i + p_i + q_i`; sau khi chọn trở thành `EFT_ijm + q_i`, không nhỏ hơn giá trị cũ vì EST ≥ r\_i và PT\_ijm ≥ p\_i; số hạng max C đã xếp được thêm EFT\_ijm, không vượt `EFT_ijm + q_i`. Gọi a là max mọi số hạng không liên quan tới i. Khi đó `LB₀_t = max(a, giá trị cũ)` và `LB₀_{t+1} = max(a, EFT_ijm + q_i) = max(LB₀_t, EFT_ijm + q_i)`. Với cận dưới có xét máy, mỗi lần dispatch chỉ thêm ràng buộc nên cận không giảm, và các đường qua i có giá trị ít nhất `EFT_ijm + q_i`, suy ra bất đẳng thức. ∎

### Những gì không chứng minh

Không có định lý về khả năng học, tổng quát hóa hay tối ưu của policy; các tuyên bố đó chỉ xuất hiện dưới dạng giả thuyết thực nghiệm.

## 5. Thiết kế thực nghiệm

### 5.1 Thiết lập

Dữ liệu: SD2, 16 biến thể, sinh y như Phụ lục C.1 của SchedFormer (R: một nửa job RT = 0, còn lại U(1, 10|J|); S: U(1, 50); M: MI ∈ U(4, 8), MD theo paper; T: U(1, 40)). Train trên 10×5; test 10×5, 20×5, 20×10 (100 instance/biến thể, y như paper), thêm 40×10, 50×20, 100×20. Ba phiên bản TropicalSched TS(16V), TS(4V), TS(1V). Phần cứng tham chiếu: RTX 4090 24GB. Toàn bộ hyperparameter huấn luyện như §3.6, **3 seed** cho mô hình chính.

### 5.2 Baseline

- Chính xác: OR-Tools CP-SAT (60/120/180s theo cỡ).
- PDR: FIFO, MOR, MWKR với chọn máy theo EFT (như paper).
- Neural: HGNN, DAN, ReSched, **SchedFormer SF(16V)/(4V)/(1V)** (mã công khai, chạy lại cùng seed).
- **SF+HTS:** SchedFormer cộng đúng các feature r, q, slack, ΔLB của TSR, giữ nguyên kiến trúc. Baseline bắt buộc để tách feature và kiến trúc.
- **SF-large:** SchedFormer tăng tham số/độ sâu để khớp TropicalSched.
- Metaheuristic: BRKGA cùng giới hạn thời gian paper.

### 5.3 Đo lường và thống kê

Gap trung bình theo makespan tới SF(16V) (để liên tục với paper) và tới OR-Tools/best-known khi có. Báo mean ± std theo seed. Kiểm định Wilcoxon signed-rank hai phía theo instance, hiệu chỉnh Holm trên toàn bộ tập dữ liệu, kèm khoảng tin cậy bootstrap 95% của chênh lệch tương đối theo cặp. Báo thời gian, bộ nhớ đỉnh và số tham số.

### 5.4 Danh sách thí nghiệm

**E0 – Go/No-go (làm đầu tiên, 1 seed, 16V, 3 cỡ).** So SF với SF+HTS (SF+HTS thực chất thêm tổng công việc còn lại của job, thời điểm sẵn sàng sớm nhất, slack theo job và ΔLB; operation feature gốc không có tổng công việc còn lại của job, nên kết quả cho biết phần nào chỉ đến từ việc đưa remaining-work vào). Quy tắc quyết định (ngưỡng mang tính hướng dẫn): nếu SF+HTS cải thiện gap trung bình ≥ 1%, feature là đóng góp thật và TDA phải thắng SF+HTS mới được claim; nếu < 0.3%, trọng tâm dời sang TDA và lý thuyết, TSR chỉ là phần phụ.

**E1 – Kết quả chính (RQ1, RQ2).** 16 biến thể × 3 cỡ với toàn bộ baseline.

**E2 – Zero-shot biến thể (RQ3).** (i) TS(4V), TS(1V) như paper; (ii) **leave-combination-out**: train 12 biến thể, giữ lại RSMT, SMT, ST, RM; (iii) **leave-constraint-out**: train chỉ trên biến thể không có S (hoặc không có M), test trên biến thể có chúng. Đây là bài kiểm tra mạnh nhất vì ràng buộc hoàn toàn chưa thấy.

**E3 – Ràng buộc mới (RQ3).** Zero-shot, không huấn luyện lại, với (a) time-lag d ∈ U(1, 20) giữa các operation liên tiếp (Eq. 14); (b) setup bắt đầu sau khi cả operation và máy sẵn sàng (Eq. 12); (c) maintenance song song với setup (Eq. 13). Mọi neural baseline nhận EST/EFT được tính lại bởi cùng simulator để công bằng. TS thêm loại cung vào TSR. Kỳ vọng: khoảng cách TS so với SF mở rộng so với ràng buộc đã thấy (giả thuyết H4).

**E4 – Mở rộng kích thước và chi phí (RQ4).** 20×5 tới 100×20 và 100×60; vẽ thời gian và bộ nhớ theo |O|; so TS đầy đủ với TS + pruning (w ∈ {2, 3, 5}, s\_max ∈ khoảng slack) và với D.4 của paper.

**E5 – Distribution shift.** Bài báo: 1.5× và 2× (Medium, High). Thêm: nhân thang PT lên 2× và 5× (kiểm tra phần co giãn không bất biến), cộng hằng số vào RT (kiểm tra bất biến tịnh tiến), và phân phối PT đuôi nặng. Đối chiếu với cận Hệ quả 1.2.

**E6 – Benchmark.** Hurink (edata, rdata, vdata), Behnke (đến 100×60), JSSP (TA, DMU, LA), FFSP (20/50/100 × 3 × 4, 24 mẫu mỗi instance), cùng bảng baseline như paper.

**E7 – Sampling và so với metaheuristic.** Best-of-100 so với ReSched-S và SF-S; so BRKGA với thời gian ngang nhau.

**E8 – Ablation** (1 seed, 16V, 3 cỡ; chọn lại 3 seed cho các mục quyết định). Hai baseline bắt buộc cho N3 nằm ngoài bảng: (o) MHTA nguyên bản của Hashemi et al. thay EE-MHCA, có thêm edge vào k; (p) TDA huấn luyện bằng hard max từ đầu, không lịch τ. Các cấu hình a–n:

| ID | Cấu hình | Câu hỏi |
| --- | --- | --- |
| a | TSR + EE-MHCA (tức SF+HTS) | Feature đơn lẻ |
| b | USR + TDA | Attention đơn lẻ |
| c | TSR + TDA (đầy đủ) | Tổng thể |
| d | Từng feature bỏ lần lượt: r, q, slack, ΔLB | Feature nào quan trọng |
| e | hard max vs soft-tropical; τ\_end ∈ {0.01, 0.05, 0.2}; không anneal | Vai trò lịch τ |
| f | Chỉ max-plus vs hai cực | Giá trị của min-plus |
| g | Bias chuỗi job vs RoPE vs Hilbert bias vs không bias | Nguồn thông tin quan hệ |
| h | Trộn Euclid vs trộn max-plus | Mức ‘thuần’ tropical |
| i | Head MLP vs head hữu tỉ nhiệt đới | Head |
| j | Equivariant time-stream bật/tắt | Bất biến cấu trúc |
| k | Recurrent TDA, K ∈ {1, 2, 4} | Độ sâu lan truyền |
| l | L ∈ {1, 2, 3} | Độ sâu |
| m | Có và không SAB O2O/M2M | Đóng góp từng khối |
| n | SF-large | Loại giải thích do tham số |

**E9 – Kiểm chứng lý thuyết.** (1) Probe longest-path: huấn luyện từng kiến trúc (TDA, EE-MHCA, softmax SAB) hồi quy longest-path trên DAG ngẫu nhiên, test ở đường kính lớn hơn lúc train, đo sai số theo độ sâu (kiểm Mệnh đề 2b, Nhận xét 2c). (2) Đo thực nghiệm độ lệch soft–hard theo τ (Mệnh đề 4). (3) Kiểm tra đơn vị: longest-path từ G\_σ bằng makespan từ simulator và bằng CP-SAT trên 10⁴ lịch ngẫu nhiên (Định lý 1, Mệnh đề 5).

**E10 – Diễn giải.** Tỉ lệ quyết định chọn operation có slack = 0 (đường găng); tương quan giữa trọng số điểm TDA và slack; trực quan hóa theo kiểu Hình 6 của paper.

### 5.5 Giả thuyết và tiêu chí

| Giả thuyết | Tiêu chí ủng hộ | Nếu sai |
| --- | --- | --- |
| H1: TSR cải thiện SF | SF+HTS thắng SF có ý nghĩa (E0, E1) | Dời trọng tâm sang TDA/lý thuyết |
| H2: TDA thắng EE-MHCA khi cùng feature | (c) thắng (a) có ý nghĩa, kích thước hiệu ứng ≥ 0.5% | Phát biểu lại: đóng góp là biểu diễn và lý thuyết |
| H3: Kết hợp thắng SF+HTS | (c) thắng (a), hiệu chỉnh Holm | Chỉ claim đóng góp của phần thắng |
| H4: Zero-shot ràng buộc mới tốt hơn | E2, E3: khoảng cách TS–SF lớn hơn so với ràng buộc đã thấy | Giảm claim ‘zero-shot’ |
| H5: Bền hơn khi shift | Suy giảm tương đối thấp hơn SF ở E5 | Bỏ claim robustness |
| H6: Chi phí chấp nhận được | TS+pruning ≤ 1.5× thời gian SF ở 20×10 và thua lỗ ≤ 0.3% so với TS đầy đủ | Dùng TS chỉ cho cỡ nhỏ, nêu rõ hạn chế |
| H7: TDA lan truyền sâu tốt hơn | E9(1) sai số theo độ sâu thấp hơn rõ rệt | Bỏ phần claim về độ sâu |

### 5.6 Ước lượng tài nguyên

SchedFormer 16V mất 15.2h trên RTX 4090 (Bảng 7). Giả định TropicalSched chậm 1.5–2.5 lần (≈ 30h/lần chạy). Ước lượng thô: TS chính 3 phiên bản × 3 seed ≈ 270h; SF+HTS 3 phiên bản × 3 seed ≈ 150h; chạy lại SF, DAN, ReSched nhiều seed ≈ 100h; 14 ablation ≈ 420h; tổng ≈ 1.000 giờ GPU. Có thể cắt bằng cách bỏ ablation phụ nếu E0 cho kết quả rõ.

## 6. Rủi ro, hạn chế, phương án dự phòng

1. **Feature ăn hết cải thiện (H1 đúng, H2 sai).** Dự phòng: paper chuyển thành ‘đồ thị ràng buộc + lookahead chính xác + lý thuyết’, TDA là biến thể.
2. **Gradient thưa hoặc bất ổn khi τ nhỏ.** Dự phòng: τ\_end lớn hơn, đầu mixture hai cực, warm-start từ SchedFormer, clip gradient.
3. **Chi phí bộ nhớ LSE.** Dự phòng: kernel Triton tự viết, giảm d\_h, pruning.
4. **Phản biện ‘max thay softmax’.** Phòng bằng E8(e, f, h) và E9; cam kết trộn Euclid minh bạch.
5. **Cận dưới không phải giá trị thật.** Head/tail của operation chưa xếp là cận dưới; tranh chấp tài nguyên vẫn do mạng học. Ghi rõ.
6. **Phạm vi lý thuyết.** Không phủ time windows, deadline cứng, mục tiêu khác makespan. Mở rộng sang tardiness có thể thêm feature slack tới due date, như hướng của paper gốc.
7. **Tính công bằng baseline.** Mọi baseline nhận cùng EST/EFT; SF+HTS và SF-large đóng vai kiểm soát. Báo cáo cả kết quả bất lợi.
8. **Đồng thời với công trình khác.** Đã đọc Tropical Attention (Hashemi et al., NeurIPS 2025); còn cần tìm các bài ‘max-plus + neural scheduling’ để cập nhật mục novelty.

## 7. Kế hoạch và cấu trúc paper

| Tuần | Công việc |
| --- | --- |
| 1–2 | Mở rộng simulator: tính r, q, slack, LB₀, ΔLB dạng đóng; unit test E9(3) và §10.5 |
| 2–3 | **E0** (go/no-go) |
| 3–8 | Cài TDA, lịch τ, huấn luyện TS(16V); debug ổn định |
| 8–14 | E1, E2, E3, E5, ablation chính (a–h) |
| 12–16 | E4, E6, E7, ablation còn lại, E9, E10 |
| 14–18 | Viết lý thuyết, hoàn chỉnh chứng minh và phụ lục |
| 18–20 | Viết paper, phản biện nội bộ, chuẩn bị mã |

Mốc hướng tới NeurIPS 2027 (deadline thường vào khoảng tháng 5, cần kiểm tra lại).

**Cấu trúc paper:** 1 Giới thiệu; 2 Liên quan; 3 Tiền đề (FJSSP, đại số max-plus); 4 TropicalSched (TSR, TDA, huấn luyện); 5 Lý thuyết (Định lý 1–2, Mệnh đề 3–5); 6 Thực nghiệm (E1–E7); 7 Ablation và phân tích (E8–E10); 8 Kết luận và hạn chế. Phụ lục: chứng minh đầy đủ, bảng 16 biến thể, chi tiết cài đặt, kết quả từng biến thể, benchmark.

## 8. Tài liệu cần đọc lại và kiểm chứng

- Hashemi et al. 2025, *Tropical Attention* (NeurIPS 2025, arXiv 2505.17190; đã đọc, cần đọc kỹ Định lý C.4–C.5 và Phụ lục B khi trích).
- Zhang, Naitzat, Lim 2018, *Tropical geometry of deep neural networks*; Maragos, Charisopoulos, Theodosis 2021.
- Baccelli, Cohen, Olsder, Quadrat 1992, *Synchronization and Linearity*; Heidergott, Olsder, van der Woude 2006, *Max Plus at Work*.
- Xu et al. 2020; Veličković & Blundell 2021 (neural algorithmic reasoning, max aggregation); Dudzik & Veličković 2022 (GNN là lập trình động); Bacciu, Landolfi, Numeroso 2023 (góc nhìn nhiệt đới cho GNN); Joswig & Schröter 2022 (parametric shortest path qua hình học nhiệt đới).
- Gunawardena và cộng sự về hàm min-max (cho Hệ quả 1.1).
- Toàn bộ trích dẫn ở trên nên được xác minh bằng bản gốc trước khi đưa vào bài.

## 9. Khả năng tái lập

Công bố mã (mở rộng từ kho SchedFormer), seed, checkpoint, script sinh dữ liệu cho E2/E3 (kể cả cách chia leave-out), cấu hình ablation và kiểm tra đơn vị longest-path. Báo cáo thời gian huấn luyện thực tế và phần cứng.

## 10. Hướng dẫn cài đặt chi tiết (dành cho Agent)

### 10.0 Đọc trước khi code

Tên file, tên biến và shape bên dưới lấy từ **bản tóm tắt code do một agent khác viết**, chưa đối chiếu với mã thật. Có chỗ lệch với paper: bản tóm tắt nói train khoảng 4–5 giờ, còn paper (Bảng 7) ghi 15.2 giờ cho SF(16V) với G = 128; số tham số 1.5–2M và việc dùng AMP cũng chưa được xác minh. Agent phải làm checklist dưới đây **trước khi sửa bất cứ thứ gì** và ghi kết quả vào docs/NOTES.md.

| ID | Cần xác minh | Cách kiểm |
| --- | --- | --- |
| V1 | Shape thật của fea\_j \[E,N,2\], fea\_m \[E,M,4\], fea\_pairs/fea\_all\_pairs \[E,N,M,3\] | In shape ở bước reset và bước step đầu tiên |
| V2 | Định nghĩa next\_schedule\_time (T^t): có phải min EST của các cặp ứng viên | Đọc SFEnv.py, so với Phụ lục B.2 của paper |
| V3 | Nơi cộng maintenance: có phải vào mch\_free\_time khi đếm đạt MI | Tìm cnt, maint\_time, maint\_ops\_left |
| V4 | Cách chọn candidate: mỗi job đúng một op kế tiếp, job xong thì bị mask | Đọc phần gather candidate và dynamic\_pair\_mask |
| V5 | Op hoàn thành và máy hết việc có bị bỏ khỏi đồ thị hay chỉ bị mask | Đọc common\_utils.graph\_generator |
| V6 | Chữ ký của TransformerConv2 và EdgeUpdater | Đọc attention\_layer.py |
| V7 | Cờ bật/tắt từng ràng buộc R, S, M, T và flag\_multi, flag\_full | Đọc params.py, data\_utils.py |
| V8 | Tái lập số của paper | Chạy test.py: SF(16V) trên FJSSP phải ra makespan trung bình gần 356.56 (10×5), 624.45 (20×5), 515.47 (20×10) (Bảng 9), sai số ±1% với checkpoint công khai nếu có, ±2% nếu train lại |

Nếu V1–V8 mâu thuẫn với tài liệu này, **tin mã thật** và báo lại thay vì tự suy đoán.

### 10.1 Nguyên tắc làm việc

- Mọi thay đổi đi qua cờ trong params.py; **khi tất cả cờ mới tắt, đầu ra phải giống hệt SchedFormer gốc** (kiểm bằng test bit-exact trên 100 instance, seed cố định).
- Một thay đổi một commit, mỗi thay đổi có unit test.
- Không sửa file dữ liệu và checkpoint gốc; sinh dữ liệu mới vào thư mục riêng.
- Ghi log đủ: seed, commit hash, cờ, τ, thời gian, bộ nhớ đỉnh.

### 10.2 Bản đồ thay đổi

| File | Thay đổi |
| --- | --- |
| params.py | Thêm cờ: --use\_tsr, --attn\_type {softmax, tda, mhta}, --tau0, --tau\_end, --tau\_frac, --polarity {max, both}, --bias\_type {none, rope, chain, hilbert}, --head\_type {mlp, rational}, --lag (ràng buộc mới) |
| SFEnv.py | Thêm hàm construct\_tsr\_features(); mở rộng fea\_j từ 2 lên 5 chiều và fea\_pairs từ 3 lên 4 chiều khi use\_tsr bật |
| common\_utils.py | Truyền feature mới vào HeteroData (kích thước edge\_attr = 4) |
| model/attention\_layer.py | Thêm scatter\_lse, TropCrossAttn, TropSelfAttn, (tùy chọn) MHTABlock |
| model/SchedFormer.py | Đổi chiều đầu vào các Linear projection theo cờ; chọn khối attention theo attn\_type; nhận tau từ ngoài |
| train.py | Lịch τ, ép LSE chạy fp32, log độ thưa; không đổi ASIL |
| test.py | Nhận các cờ mới, in CSV theo (biến thể, kích thước, phương pháp) |
| tests/ (mới) | Unit test ở §10.5 và §10.7 |

### 10.3 Hiệu chỉnh thiết kế sau khi đối chiếu với code và paper (quan trọng)

Sau khi đối chiếu với code, ba chỗ trong §3.3, §3.4 và §4 của proposal đã được sửa lại theo mục này. Nếu còn câu nào ở các phần trước mâu thuẫn với mục này, Agent **không** làm theo các câu tương ứng ở phần trước.

**(a) Trong cách xây lịch kiểu dispatch, head, tail và LB có dạng đóng, không cần longest-path.** Op chưa xếp chưa có cung máy (code thật giữ node nhưng xóa hết cạnh của op hoàn thành và mask nó trong self-attention), còn thời điểm của op đã xếp đã cố định đúng. Vì vậy đường dài nhất đi qua phần chưa xếp chỉ chạy dọc chuỗi job. Hệ quả: r, q, slack, LB tính trong O(1) mỗi op bằng cộng dồn min PT, không cần duyệt DAG. Vì vậy chi phí là O(1) mỗi op, không phải O(|O|) mỗi bước. Slack cũng giống nhau cho mọi op chưa xếp trong cùng một job (vì chúng nằm trên cùng một đường), nên là đại lượng theo job.

**(b) Mệnh đề 5 đã được phát biểu lại.** Với cận dưới có xét máy (r dùng min AT⁺ của các máy khả dụng), việc chọn (i, m) làm `AT⁺_m` tăng, kéo r của các job khác tăng theo, nên `LB_{t+1}` có thể lớn hơn `max(LB_t, EFT + q_i)`. Phát biểu đúng:

- Với **LB₀** (r chỉ dùng C của op trước trong job, không xét máy): LB₀\_{t+1} = max(LB₀\_t, EFT\_ijm + q\_i), đúng bằng.
- Với LB có xét máy: LB\_{t+1} ≥ max(LB\_t, EFT\_ijm + q\_i).

Do đó feature ΔLB trong paper nên dùng **LB₀** để công thức là chính xác; thông tin về máy đã nằm sẵn trong EST/EFT của chính cặp đó. (Chứng minh cho LB₀ giữ nguyên như đã viết, vì khi đó chỉ các đường qua i bị đổi.)

**(c) Bias longest-path cho G\_O2O ít giá trị hơn dự kiến.** Giữa hai op chưa xếp cùng job, khoảng cách d\_G chỉ là tổng min PT ở giữa, tức thông tin dạng MWKR, không mang tranh chấp tài nguyên. Thông tin tranh chấp thật nằm ở feature cạnh (EST, ΔLB) và khối G\_M2M. Vì vậy giữ ablation (g) nhưng đừng kỳ vọng bias này tạo khác biệt lớn, và đừng viết nó là nguồn thông tin tranh chấp trong paper.

**(d) Hệ quả cho E0.** Op feature gốc của SchedFormer chỉ có \[đã xếp, thời gian còn lại của chính op\]; **không có tổng công việc còn lại của job**. Mạng phải tự suy ra nó qua RoPE attention. Vì thế SF+HTS rất rẻ để làm (chỉ thêm feature) và là phép thử trung thực xem phần cải thiện có chỉ đến từ việc đưa remaining-work vào hay không.

### 10.4 Pseudo-code: TSR (SFEnv.py)

Tất cả tensor có batch E (môi trường song song), J job, O op mỗi job, M máy. Mọi thời gian tính theo giá trị tuyệt đối rồi mới trừ T^t và chia pt\_upper\_bound.

```
# --- tính một lần khi reset ---
min_pt[E,J,O]      = min over eligible m of PT[e,j,o,m]
lag[E,J,O]         = 0                       # chỉ khác 0 khi bật --lag (§10.9)
step_cost[E,J,O]   = min_pt + lag            # chi phí LB của một op kể cả lag
suffix_after[E,J,O]= reverse_cumsum(step_cost) - step_cost   # tổng các op SAU o

# --- tính mỗi bước ---
cand[E,J]          # chỉ số op kế tiếp của job j (O nếu job đã xong)
C_last[E,J]        # completion của op đã xếp cuối của job (RT_j nếu chưa xếp op nào)
AT_plus[E,M]       = mch_free_time   # code thật đã cộng maint_time ngay sau op thứ MI; KHÔNG cộng lại (xem §10.11, điểm 2)

# LB0: không xét máy
r0_cand[E,J]       = C_last
job_lb0[E,J]       = r0_cand + sum(step_cost[cand..O-1])  # = r0_cand + remaining_work
LB0[E]             = max( max_j job_lb0[j] over unfinished jobs , max completed C )

# feature theo op (chỉ với op chưa xếp, k >= cand)
r[E,J,O]           = r0_cand + exclusive_cumsum(step_cost over cand..k)
q[E,J,O]           = suffix_after                        # tail, không phụ thuộc trạng thái
slack_job[E,J]     = LB0 - job_lb0                       # >= 0, bằng 0 nếu job găng

# anchor và chuẩn hóa
r_rel = clamp(r - T_t, min=0) / pt_ub
q_rel = q / pt_ub
slack_rel = slack_job / pt_ub
fea_j = concat([scheduled_flag, remain_pt, r_rel, q_rel, slack_rel], dim=-1)

# feature cạnh: thêm DeltaLB
EFT_abs[E,J,M]     = (est_rel + pt)*pt_ub + T_t         # EFT tuyệt đối cho các ứng viên
delta_lb[E,J,M]    = clamp(EFT_abs + q[cand] - LB0[:,None,None], min=0) / pt_ub
fea_pairs          = concat([pt, est, eet, delta_lb], dim=-1)
# cặp không hợp lệ: giữ pt = 0.0; est = eet = delta_lb = -1.0 (khớp code gốc, §10.11 điểm 5)
```

Với op đã xếp, đặt r\_rel = q\_rel = slack\_rel = 0 (hoặc giá trị cũ nếu code gốc giữ lại op đã xếp trong đồ thị).

### 10.5 Unit test cho TSR

- **T-a (Định lý 1):** sinh 10⁴ lịch ngẫu nhiên khả thi cho cả 16 biến thể, dựng G\_σ theo bảng §3.2, tính longest-path bằng DP theo thứ tự tô-pô, so với makespan của simulator. Phải khớp đến sai số số học.
- **T-b:** tại mỗi bước của 100 episode ngẫu nhiên, tính lại r, q, LB₀, slack bằng thủ tục brute-force trên DAG tường minh, so với công thức đóng ở §10.4.
- **T-c (Mệnh đề 5 đã sửa):** với mỗi cặp ứng viên, thực sự dispatch, tính lại LB₀; kiểm đúng bằng max(LB₀, EFT + q). Với LB có xét máy chỉ kiểm bất đẳng thức ≥.
- **T-d (bất biến tịnh tiến):** cộng c vào mọi RT\_j; makespan của cùng một chuỗi hành động phải tăng đúng c với các job mà mọi đường đều đi qua cung nguồn. (Lưu ý: máy sẵn sàng tại 0 trong paper, nên chỉ test bất biến khi cộng c cả vào thời điểm sẵn sàng ban đầu của máy.)
- **T-e:** khi tắt mọi cờ, logit khớp SchedFormer gốc với dung sai 1e-6.

### 10.6 Pseudo-code: TDA (model/attention\_layer.py)

**Hàm nền.** LSE ổn định số và scatter-LSE theo chỉ số đích:

```
def lse(x, tau, dim):                 # soft-max theo dim
    return tau * torch.logsumexp(x / tau, dim=dim)

def scatter_lse(src, index, dim_size, tau):
    # src: [E,H,dh], index: [E] (đích). tau: [1,H,1]
    m = scatter(src, index, dim=0, dim_size=dim_size, reduce='max')   # [N,H,dh]
    z = torch.exp((src - m[index]) / tau)
    s = scatter(z, index, dim=0, dim_size=dim_size, reduce='sum')
    out = m + tau * torch.log(s.clamp_min(1e-30))
    cnt = scatter(ones_like(index), index, dim=0, dim_size=dim_size, reduce='sum')
    return torch.where(cnt[:,None,None] > 0, out, torch.zeros_like(out))  # nút không có cạnh vào
```

**Khối cross-attention một chiều** (thay MixedCrossAttention cho G\_M2O hoặc G\_O2M; giữ nguyên EdgeUpdater của SchedFormer):

```
class TropCrossAttn(nn.Module):
    def __init__(self, d, H, polarity):      # polarity: tensor[H] chứa +1 hoặc -1
        self.q, self.k, self.v    = Linear(d,d), Linear(d,d), Linear(d,d)
        self.ke, self.ve          = Linear(d,d), Linear(d,d)
        self.out = Linear(d,d); self.H = H; self.dh = d // H
        self.register_buffer('pol', polarity.view(1,H,1))

    def forward(self, x_dst, y_src, e, edge_index, tau):   # tau: [1,H,1]
        src, dst = edge_index
        q = self.q(x_dst)[dst].view(-1,self.H,self.dh)
        k = self.k(y_src)[src].view(-1,self.H,self.dh) + self.ke(e).view(-1,self.H,self.dh)
        v = self.v(y_src)[src].view(-1,self.H,self.dh) + self.ve(e).view(-1,self.H,self.dh)
        s = lse(q + k, tau, dim=-1).unsqueeze(-1)          # [E,H,1], điểm vô hướng
        z = s + v                                          # [E,H,dh]
        o = self.pol * scatter_lse(self.pol * z, dst, x_dst.size(0), tau)
        return x_dst + self.out(o.reshape(x_dst.size(0), -1))
```

Sau đó giữ nguyên RMSNorm + SwiGLU với residual như SchedFormer. Khi normalization đầu vào, dùng Norm trước q, k, v như Pre-Norm gốc.

**Khối self-attention dày** (G\_O2O trong từng job và G\_M2M, kích thước n nhỏ nên dày vẫn ổn):

```
def trop_self_attn(h, mask, tau, pol, Wq, Wk, Wv, Wo, bias=None):
    # h: [B,n,d]; mask: [B,n,n] True là cấm; tau,pol: [1,H,1,1]
    q,k,v = proj(h)  # mỗi cái [B,H,n,dh]
    s = lse(q[:,:,:,None,:] + k[:,:,None,:,:], tau[...,None], dim=-1)   # [B,H,n,n]
    if bias is not None: s = s + bias                                    # [B,H,n,n]
    z = s.unsqueeze(-1) + v[:,:,None,:,:]                               # [B,H,n,n,dh]
    z = pol[...,None] * z
    z = z.masked_fill(mask[:,None,:,:,None], float('-inf'))
    o = pol * (tau * torch.logsumexp(z / tau[...,None], dim=3))          # [B,H,n,dh]
    return h + Wo(o.permute(0,2,1,3).reshape(h.size(0), h.size(1), -1))
```

Bộ nhớ cỡ B·H·n²·dh, với G\_O2O gom theo job thành \[B·J, n\_j, d\]. Cần xử lý hàng bị che hết (job xong): thay -inf bằng 0 sau LSE.

**Cực.** polarity: nửa số đầu +1 (max-plus), nửa còn lại -1 (min-plus). Với --polarity max thì tất cả +1.

**Bias O2O.** bias\_type chain: b\_ii' = MLP(chuẩn hóa tổng step\_cost giữa i và i', slack\_job); rope: dùng RoPE gốc (không bias); hilbert: d\_H giữa embedding hai op (baseline ablation g); none.

**Baseline MHTA nguyên bản** (để chạy ablation): lấy code từ kho công khai của Hashemi et al. (github.com/Baran-phys/Tropical-Attention), thay score bằng −d\_Hilbert(q\_i, k\_j) sau tropicalization, gộp max-plus, devaluation bằng exp. Bản gốc yêu cầu đầu vào dương (log(max(0, X))), nên feature có giá trị -1 hoặc 0 của SchedFormer cần một phép ánh xạ trước (ví dụ softplus rồi log) và phải ghi rõ đây là điều chỉnh. Để công bằng, thêm edge vào k bằng ke(e) giống TropCrossAttn.

### 10.7 Unit test cho TDA

- **T-f (Mệnh đề 2b):** với tau ≈ 1e-4, q = k = 0, edge e\_ij = A\_ij, pol = +1, một bước TropCrossAttn trên DAG ngẫu nhiên phải bằng (A ⊗ h) ⊕ b. Lặp D bước phải ra longest-path đúng (so với DP).
- **T-g (Mệnh đề 4):** với z ngẫu nhiên, kiểm max z ≤ lse ≤ max z + tau·log n; kiểm L lớp xếp chồng lệch không quá L·tau·log n.
- **T-h:** gradient hữu hạn (không NaN) với tau từ 1.0 xuống 0.01, kể cả hàng bị che hết.
- **T-i:** đầu ra không đổi khi hoán vị thứ tự cạnh (độc lập thứ tự).
- **T-j:** attn\_type softmax cho kết quả giống SchedFormer gốc (bit-exact).

### 10.8 Huấn luyện (train.py)

```
def tau_at(it, E, tau0, tau_end, frac):         # frac = 0.8
    p = min(it / (frac * E), 1.0)
    return tau0 * (tau_end / tau0) ** p          # tau0=1.0, tau_end=0.05

# trong vòng lặp
tau = tau_at(it, E, args.tau0, args.tau_end, args.tau_frac)
model.set_tau(tau)                                # nhân hệ số m_h = [0.5,1,2,4,...] cho từng đầu
with torch.no_grad():  rollout_with_sampling(...) # dùng cùng tau
loss = imitation_replay_loss(...)                 # ASIL không đổi
```

- Bọc phần LSE trong khối tắt autocast (chạy fp32) để tránh tràn số khi chia cho tau nhỏ.
- Log mỗi 50 iteration: tau, entropy trung bình của softmax((s+v)/tau) theo đầu (đo độ thưa), norm gradient, makespan trung bình của pseudo-label.
- Giữ nguyên mọi siêu tham số khác: E = 4000, B = 50, G = 128, AdamW (0.9, 0.95), weight decay 0.1, lr 3e-4 với warmup 0.1E rồi giảm tuyến tính.
- Nếu loss không giảm khi tau nhỏ: tăng tau\_end, hoặc khởi tạo từ checkpoint SchedFormer cho các tham số dùng chung.

### 10.9 Ràng buộc mới cho E3 (zero-shot)

Chỉ sửa môi trường, **không** đổi đầu vào mạng:

```
# Eq. 14: time-lag d[j,i] giữa op i và i+1
candidate_free_time = C_prev + lag[j,i-1]          # trước khi cộng trans_time
step_cost           = min_pt + lag                 # để q và r (§10.4) tính cả lag

# Eq. 12: setup chỉ bắt đầu sau khi op và máy đều sẵn sàng
pair_free_after = max(candidate_free_time + trans_time,
                      mch_free_time) + setup_time

# Eq. 13: maintenance song song với setup
pair_free_after = max(candidate_free_time + trans_time,
                      mch_free_time_base + max(maint_pending, setup_time))
```

Các cờ này mặc định tắt, dữ liệu E3 sinh bằng script riêng; không được lộ trong lúc train.

### 10.10 Thứ tự thực hiện và tiêu chí nghiệm thu

| Mốc | Việc | Nghiệm thu |
| --- | --- | --- |
| M0 | Xác minh V1–V8, tái lập Bảng 9 | Khớp số paper trong ±1–2% |
| M1 | construct\_tsr\_features + T-a, T-b, T-c, T-e | Mọi test qua; cờ tắt thì bit-exact |
| M2 | **E0:** SF+HTS (chỉ feature, chưa đổi attention), 16V, 1 seed, 3 cỡ | Có bảng gap so với SF; áp quy tắc quyết định ở §5.4 |
| M3 | TropCrossAttn, trop\_self\_attn + T-f đến T-j | Mọi test qua |
| M4 | Train TS(16V) với lịch τ, theo dõi độ thưa | Loss ổn định, gap không tệ hơn SF quá 1% sau 25% số iteration |
| M5 | Script E1–E7, thống kê (Wilcoxon theo instance, hiệu chỉnh Holm, bootstrap CI) | Sinh CSV và bảng tự động |
| M6 | Ablation E8 (kể cả MHTA nguyên bản và hard max từ đầu) | Mỗi cấu hình có log và checkpoint |

**Lỗi hay gặp:** NaN do -inf trong LSE (xử lý hàng bị che hết); quên chạy LSE ở fp32; lệch chiều Linear khi đổi 2→5 và 3→4; quên anchor r theo T^t; để cờ ràng buộc mới lọt vào dữ liệu train; so sánh không công bằng vì baseline không nhận cùng EST/EFT.

### 10.11 Đối chiếu M0 với code thật (kết quả V1–V7)

V1–V7 khớp cấu trúc với proposal; có tám điểm cần áp dụng khi làm M1, trong đó điểm 2, 4 và 6 ảnh hưởng trực tiếp đến cách viết code.

| # | Phát hiện trong code thật | Việc phải làm ở M1 |
| --- | --- | --- |
| 1 | `T^t` = 0 khi reset; khi step là min của `max(candidate_free_time, mch_free_time)` trên cặp hợp lệ, chưa cộng trans và setup | Giữ `r_rel = clamp(r − T^t, 0)`; `est = pfa − T^t ≥ 0` vẫn đúng; Mệnh đề 3 vẫn đúng vì `T^t` tịnh tiến-tương đẳng |
| 2 | Maintenance được cộng ngay: sau op thứ MI, `maint_time` vào `mch_free_time` (qua `_maintenance_due_mask`) rồi reset bộ đếm | `AT_plus = mch_free_time`, **không** cộng thêm `maint_time * (cnt == MI)` (sẽ đếm đôi). Khi tắt M, `maint_k = 0`, nên mọi phép so `cnt == MI` phải kèm điều kiện `MI > 0` hoặc gọi lại `_maintenance_due_mask` |
| 3 | Node op và máy không bị xóa khỏi tensor, chỉ xóa cạnh (`alive_process_relation`) và mask trong self-attention | Giữ guard `cnt > 0` trong `scatter_lse`; với op đã xếp đặt r, q, slack = 0; bám đúng cực mask: `op_full_mask` True = op bị loại, `mc_full_mask` True = máy còn việc |
| 4 | Có hai tensor cặp: `fea_pairs [E,J,M,3]` cho head quyết định và `fea_all_pairs [E,N,M,3]` cho cạnh đồ thị | Thêm ΔLB vào cả hai. Với op không phải candidate, est và eet đã là -1 theo quy ước paper nên ΔLB cũng đặt -1; q của op không phải candidate vẫn dùng ở feature op |
| 5 | Cặp không hợp lệ: `pt = 0.0`, `est = eet = -1.0` | Giữ `pt = 0.0`, đặt `delta_lb = -1.0` |
| 6 | `MixedCrossAttention` = `HeteroConv(TransformerConv2(..., edge_dim, beta=False, root_weight=False))` rồi `self.mix`; `EdgeUpdater(e_attr, x_src, y_dst)` | Cài `TropConv` là lớp con `MessagePassing` cùng chữ ký (x, edge\_index, edge\_attr), gộp bằng `scatter_lse`, cắm vào chỗ `TransformerConv2` trong `HeteroConv`; giữ nguyên `self.mix` và `EdgeUpdater` |
| 7 | Song song có mảng `true_*` (ví dụ `true_mch_free_time`, `true_maint_time`) và mảng đã chuẩn hóa | Tính r, q, LB₀ trên mảng `true_*`, chia `pt_upper_bound` một lần; không trộn hai loại |
| 8 | Cờ ràng buộc: `--flag_ready`, `--flag_setup`, `--flag_maintenance`, `--flag_trans`; `data_utils.py` zero-out ràng buộc tắt | Thêm cờ tương tự cho TSR và lag; xác nhận bit-exact khi `use_tsr` tắt |

Sau khi áp dụng tám điểm này, mốc M1 có thể bắt đầu.
