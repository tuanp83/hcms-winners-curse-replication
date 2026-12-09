# Kế hoạch phân tích định trước — ứng dụng SIH/SUS (K3M, Mục 7)

Ghi ngày 08/12/2026, trước khi tính bất kỳ SMR nào. Mọi thay đổi sau đó được ghi ở cuối tệp, kèm lý do.

## 1. Dữ liệu
- SIH/SUS RD (DATASUS FTP), thẩm quyền 01/2018–03/2020 và 01/2022–03/2024; năm theo ngày ra viện (DT_SAIDA): 2018, 2019 (chính), 2022, 2023 (ổn định).
- CNES ST, LT, PF thẩm quyền 12/2019 (đầu vào T1 chính) và 12/2023.

## 2. Mẫu lượt nhập viện
- IDENT = 1 (AIH thường); loại AIH tiếp nối/dài ngày. Bỏ N_AIH trùng (giữ bản ghi thẩm quyền muộn nhất).
- Loại chuyên khoa giường ESPEC 02 (sản), 04 (mạn tính), 05 (tâm thần), 06 (lao), 08 (phục hồi chức năng), leito-dia (09 trở lên); loại chẩn đoán chính chương O. Lý do: tử vong không phải kết cục chất lượng phù hợp cho các nhóm này, hoặc là lưu trú dài ngày.
- Giữ ESPEC 01 (ngoại), 03 (nội), 07 (nhi).

## 3. Mẫu bệnh viện
- CNES ST: TP_UNID = 05 (bệnh viện đa khoa); pháp nhân công (NAT_JUR bắt đầu bằng 1) hoặc phi lợi nhuận (bắt đầu bằng 3).
- Có ≥ 100 lượt nhập viện đủ điều kiện mỗi năm 2018 và 2019 (bảng cân bằng hai năm); có dữ liệu CNES 12/2019.
- Tương tự cho 2022–2023.

## 4. Mô hình rủi ro
- HistGradientBoosting (scikit-learn), cross-fitting 5 nhóm theo bệnh viện (GroupKFold theo CNES).
- Biến: tuổi (năm, quy đổi theo COD_IDADE), giới, tính chất nhập viện (CAR_INT), chương ICD-10 chẩn đoán chính, mã ICD-10 3 ký tự chẩn đoán chính và thủ thuật chính (PROC_REA) mã hóa mục tiêu (target encoding có làm trơn) chỉ trên dữ liệu huấn luyện của từng nhóm, nhóm-phân nhóm thủ thuật (4 chữ số đầu), số chẩn đoán phụ, có dùng hồi sức (UTI_MES_TO > 0 hoặc MARCA_UTI ≠ 00), năm.
- Không dùng: DIAS_PERM, mọi biến giá trị (VAL_*, US_TOT), COBRANCA, mọi biến định danh hay vị trí (CNES, CGC_HOSP, CNPJ_MANT, MUNIC_MOV, MUNIC_RES, CEP, UF_ZI, GESTAO, NAT_JUR, COMPLEX).
- Huấn luyện trên mẫu ngẫu nhiên tối đa 3 triệu lượt của các nhóm còn lại; dự báo cho mọi lượt của nhóm giữ lại.
- Hiệu chuẩn trên dữ liệu giữ lại: O/E chung, hệ số chặn và độ dốc hiệu chuẩn, AUC; nhóm gần biên = bệnh viện ở thập phân vị thấp nhất của log-SMR co rút EB: báo cáo AUC và độ dốc hiệu chuẩn.

## 5. Đại lượng
- Ỹ_i = log((O_i+½)/Ê_i); σ̂_i² theo (eq:sigpbc), chặn dưới 0,1/(O_i+½) (báo cáo số bệnh viện chạm chặn).
- φ̂ theo (eq:phihat) từ 2018 và 2019.
- Phân tích chính: gộp 2018–2019, phương sai σ̂²(gộp) + φ̂/2.
- f̂₀ = 0,09 / (q₀,₁₀ − q₀,₀₁) của Ỹ trong nhóm một phần ba bệnh viện có Ê lớn nhất.
- σ_med = trung vị của căn phương sai nhiễu. m = lớn nhất sao cho (m−1) f̂₀ σ_med ≤ 0,7, tối thiểu 2; cơ sở ba hàm. Báo cáo thêm m ∈ {2,3,5}.
- R̂_n theo (eq:Rnhat); SE₀ = độ lệch chuẩn subsampling của min Ỹ (b = ⌊n^0,7⌋, 1.000 lần, không hoàn lại) nhân b/n (tốc độ n⁻¹ dưới CRS).
- Chuẩn: biên DEA (min Ỹ), order-m không hiệu chỉnh, EB (θ_m của Ỹ co rút), NPMLE Poisson (có φ̂), order-m SIMEX; SE từ hàm ảnh hưởng.
- Gắn cờ: z_i = (Ỹ_i − chuẩn)/√(σ̂_i²+φ̂/2) > 1,645. Không có “sự thật” trong dữ liệu thật: số chênh giữa order-m không hiệu chỉnh và order-m SIMEX (cùng đại lượng đích) là số gắn cờ do lệch của chuẩn. Chỉ báo cáo số đếm, không nêu tên bệnh viện.
- Đổi nhóm tứ phân vị: Ỹ thô so với Ỹ co rút EB.
- Case-mix δ: chênh θ̂ giữa mô hình đầy đủ và mô hình rút gọn (tuổi, giới, chương ICD); khoảng bền vững theo (eq:sens).

## 6. T1
- DEA VRS hướng đầu ra, năm 2019. Đầu vào: giường SUS không hồi sức, giường hồi sức SUS (CNES LT), bác sĩ FTE và điều dưỡng (CBO 2235) FTE (CNES PF, giờ/40). Đầu ra: tổng trọng số SIGTAP mọi lượt nhập viện SUS của bệnh viện năm 2019 (mọi chuyên khoa), trọng số = VAL_TOT trung bình toàn quốc của PROC_REA chia VAL_TOT trung bình chung.
- Bảng chéo tứ phân vị hiệu quả kỹ thuật × hiệu quả chất lượng: không hiệu chỉnh exp(min Ỹ − Ỹ_i) và có hiệu chỉnh exp(θ̂ − Ỹ_i^EB).

## 7. Số lượng–kết quả
- Ba nhóm theo tam phân vị Ê; W (Mệnh đề S-prop:rts), có hiệu chỉnh (SIMEX) và không (order-m thô, SE hàm ảnh hưởng), cùng m.
- Gộp mọi chẩn đoán và ba nhóm bệnh: I21; I60–I64; J12–J18 (bệnh viện có ≥ 30 ca của nhóm bệnh trong hai năm); m theo cùng quy tắc trong từng phân tích.

## 8. Độ nhạy
(a) tử vong trong 7 ngày đầu; (b-i) loại lượt chuyển viện đi (COBRANCA 31) — chuyển đến không nhận diện được trong RD; (b-ii) tính chuyển đi như tử vong; (c) chỉ nhập viện cấp cứu (CAR_INT ≠ 01); (d) loại bệnh viện có trung vị ngày nằm viện ở thập phân vị thấp nhất; (e) 2022–2023.

## Thay đổi sau khi xem dữ liệu
(chưa có)
- 08/12/2026, sau khi chạy thử trên 5 bang đầu (chưa xem kết quả toàn quốc): phát hiện các bệnh viện ghi 0 tử vong dù số tử vong kỳ vọng 15–28 (ví dụ 1.230 lượt, 100% mã ra viện 12, không tử vong, không chuyển viện) — lỗi ghi nhận kết cục, không phải chất lượng. Thêm quy tắc chất lượng dữ liệu: loại bệnh viện không ghi nhận ca tử vong nào (MORTE) trong ít nhất một năm của giai đoạn, tính trên mọi lượt đủ điều kiện. Áp dụng cho mọi phân tích; báo cáo thêm phân tích độ nhạy giữ lại các bệnh viện này.
- 08/12/2026, cùng lần chạy thử: thêm trần m ≤ 10 (lưới m đã kiểm chứng trong mô phỏng D1–D4); khi f̂₀ nhỏ quy tắc có thể cho m lớn hơn số bệnh viện mỗi nhóm.
- 09/12/2026, sau khi có kết quả toàn quốc (bổ sung, không thay phân tích chính): (1) mô hình rủi ro không có biến dùng hồi sức (biến này có thể phản ánh năng lực hồi sức của bệnh viện, giả định A5), chạy lại chuẩn chính và kiểm định số lượng–kết quả; (2) T1 loại 1% bệnh viện có nhân lực (bác sĩ + điều dưỡng FTE) trên lượt nhập viện thấp nhất, kiểm tra hệ số Spearman và bảng chéo. T1 không dùng subsampling (chỉ ước lượng điểm).
- 09/12/2026, phân tích bổ sung (ghi trước khi chạy). Phân tích chính giữ nguyên. Bổ sung (tệp code/rev.py, kết quả work/results_rev.json, không ghi đè results.json):
  (R1) Sàng lọc theo mức không hợp lý Poisson, thay thế quy tắc O = 0 trong một phân tích song song: trên 3.038 bệnh viện (trước khi loại 0 tử vong), loại bệnh viện nếu ở ít nhất một năm P(Poisson(0,25·Ê_iy) ≤ O_iy) < 0,001; 0,25 thấp hơn chuẩn order-10 SIMEX của phân tích chính (0,27). Báo cáo số bị loại theo tam phân vị Ê, phần trùng với nhóm 0 tử vong, biên DEA, chuẩn order-m, gắn cờ, kiểm định số lượng–kết quả.
  (R2) Sửa lỗi mã hóa phân tích “loại nằm viện ngắn”: trung vị ngày nằm viện nguyên có nhiều giá trị trùng tại ngưỡng nên điều kiện “> phân vị 10%” loại quá nhiều bệnh viện. Sửa: xếp hạng 2.697 bệnh viện của mẫu chính theo trung vị ngày nằm viện (phá hòa bằng trung bình ngày nằm viện), loại 10% thấp nhất (270 bệnh viện).
  (R3) Số lượng–kết quả: (a) tam phân vị theo số lượt nhập viện hai năm; (b) tách theo có/không có giường hồi sức SUS (CNES 12/2019), tam phân vị Ê trong từng nhóm.
  (R4) T1: hiệu quả order-m hướng đầu ra (Cazals–Florens–Simar), m ∈ {25; 50}, 200 lần rút, cùng đầu vào/đầu ra; Spearman với hiệu quả chất lượng.
  (R5) φ̂ chưa cắt tại 0 và sai số chuẩn bootstrap theo bệnh viện (500 lần) cho phân tích chính, ba nhóm bệnh và 2022–2023.
  (R6) Sai số chuẩn bootstrap (500 lần) của f̂₀ và khoảng m tương ứng của quy tắc.
  (R7) Gắn cờ so với mức trung bình có quá phân tán (biểu đồ phễu, hiệu ứng ngẫu nhiên cộng, τ² theo mô-men DerSimonian–Laird): z = (Ỹ − log(ΣO/ΣÊ))/√(σ̂²+φ̂/2+τ̂²) > 1,645 và > 3,09; và phân phối hiệu quả chất lượng λ̂ = exp(chuẩn − Ỹ^EB) theo chuẩn DEA và chuẩn SIMEX.
  (R8) δ case-mix cho ba nhóm bệnh (mô hình rút gọn tuổi, giới, chương ICD).
  (R9) Đặc điểm bệnh viện xác định biên DEA và 1%, 2% bệnh viện có log-SMR thấp nhất so với phần còn lại: tỷ lệ chuyển viện đi, trung vị ngày nằm viện, tỷ lệ mã ra viện 12, tỷ lệ cấp cứu, tuổi; chỉ số tổng hợp, không nêu tên.
  (R10, thêm sau khi xem R5; ghi vào nhật ký sau khi đã chạy (a) và (b)) φ̂ chưa cắt ở ba nhóm bệnh âm (−0,04 đến −0,08). Kiểm tra: (a) null cấp bệnh nhân (Bernoulli từng ca, SMR cố định, không quá phân tán; rev_phisim2.py, 100 lần) cho φ̂ chưa cắt trung bình −0,026 đến −0,032 (ước lượng (5) lệch âm khi số ca nhỏ); (b) độ nhạy: phương sai nhiễu nhóm bệnh cộng phần âm vượt null chia 2 (rev_cond_adj.py).
- 09/12/2026, vòng bổ sung thứ hai (ghi trước khi chạy; tệp code/rev2.py, code/sim_cov.py; kết quả work/results_rev2.json, work/sim_cov.json; không ghi đè các tệp trước):
  (R11) Sàng lọc độ phủ tử vong theo cơ sở, SIH so với SIM. Với mỗi bệnh viện và mỗi năm 2018, 2019: D_SIM = số giấy chứng tử SIM (tệp DO{UF}{năm}) có LOCOCOR = 1 (bệnh viện) và CODESTAB = CNES, mọi nguyên nhân, mọi tuổi; D_SIH = số lượt RD (IDENT = 1, mọi lượt, không lọc điều kiện chọn mẫu) có MORTE = 1 tại CNES, theo năm của DT_SAIDA. Độ phủ c = D_SIH / D_SIM. Loại bệnh viện nếu ở ít nhất một năm D_SIM ≥ 10 và c < 0,25 (ngưỡng chính; độ nhạy 0,10 và 0,50); bệnh viện có D_SIM < 10 ở cả hai năm được giữ. Áp dụng trên 3.038 bệnh viện trước quy tắc 0 tử vong, thay quy tắc O = 0 và sàng lọc Poisson (R1). Báo cáo: số loại, phần trùng với nhóm 0 tử vong, biên DEA, order-m thô, SIMEX, NPMLE, gắn cờ, W theo tam phân vị Ê. SIM gồm cả người bệnh ngoài SUS nên c < 1 là bình thường ở bệnh viện có giường ngoài SUS; ngưỡng 0,25 chọn thấp vì lý do đó.
  (R12) Phương sai mẫu nhỏ: thay (eq:sigpbc) bằng v_i = Var[log(Y+½)], Y ~ Poisson(μ̂_i), μ̂_i = Ê_i exp(Ỹ_i^EB), tính đúng bằng tổng hàm khối, nhân (1 − exp(Ỹ_i^EB) S2_i/Ê_i) cho phương sai Bernoulli; áp dụng cho từng năm (φ̂) và gộp. Kiểm tra dưới null cấp bệnh nhân (như rev_phisim2, 100 lần): trung bình φ̂ chưa cắt. Báo cáo φ̂, order-m SIMEX và chênh với NPMLE cho phân tích chính và ba nhóm bệnh.
  (R13) Bootstrap tham số cho NPMLE: Ĝ = NPMLE trên dữ liệu (như phân tích chính); B = 200: θ*_i ~ Ĝ, O*_i ~ Poisson(Ê_i exp(θ*_i)) (thêm cú sốc log-chuẩn phương sai φ̂/2 nếu φ̂ > 0), ước lượng lại NPMLE, θ_m. Báo cáo SE (độ lệch chuẩn), khoảng phân vị 2,5–97,5%, độ lệch so với θ_m(Ĝ). Phân tích chính và ba nhóm bệnh, m như trong bài.
  (R14) Mô phỏng hiệu chỉnh theo dữ liệu: R = 200 tập từ Ĝ của từng phân tích với Ê_iy thật hai năm (θ_i chung hai năm; cú sốc năm phương sai φ̂ nếu φ̂ > 0); chạy toàn bộ quy trình (φ̂ theo (5), σ̂², f̂₀, quy tắc m), SIMEX aug3 và aug4 tại m của bài, NPMLE; đích θ_m(Ĝ). Báo cáo độ lệch, độ lệch chuẩn, SE trung bình, độ phủ 95% (SIMEX: SE hàm ảnh hưởng; NPMLE: SE bootstrap R13), và kết quả khi dùng phương sai R12.
  (R15) Bootstrap toàn quy trình theo bệnh viện: B = 500 lần lấy mẫu lại bệnh viện; mỗi lần tính lại φ̂, f̂₀, σ̂_med, m theo quy tắc, SIMEX aug3 tại m chọn được và tại m cố định của bài. Ê giữ cố định (mô hình rủi ro không ước lượng lại: một lần ước lượng mất khoảng 30 phút). Báo cáo phân bố m, độ lệch chuẩn bootstrap so với SE hàm ảnh hưởng. Phân tích chính và ba nhóm bệnh.
  (R16) Biểu đồ phễu: τ² DerSimonian–Laird sau khi winsor hóa Ỹ tại phân vị 2,5 và 97,5; và giới hạn chỉ Poisson (τ² = 0, φ = 0). Báo cáo số gắn cờ 95% và 99,9%. Mục tiêu cải thiện λ̂ = exp(chuẩn − Ỹ^EB) với chuẩn order-m SIMEX m ∈ {2; 3; 10} và NPMLE.
  (R14, chi tiết thêm trước khi chạy) Kết cục mô phỏng sinh ở cấp bệnh nhân: D_j ~ Bernoulli(min(1, p̂_j exp(θ_i + ε_iy))), để S2 trong (eq:sigpbc) khớp với cơ chế sinh dữ liệu. Hai loại “sự thật”: Ĝ rời rạc (NPMLE) và Ĝ làm trơn bằng N(0, h²), h ∈ {0,05; 0,10} (θ_m tính bằng tích phân số); báo cáo cả ba.
  (R11, chi tiết thêm trước khi chạy) Báo cáo theo bang tỷ lệ giấy chứng tử LOCOCOR = 1 có CODESTAB trống.
  (R17) Quy tắc chọn m khuyến nghị trong bài (ngưỡng 0,35 khi f̂₀σ̂_med ≤ 0,04) cho đột quỵ m = 9 (f̂₀σ̂_med = 0,0392), khác m = 10 theo quy tắc ghi trước (ngưỡng 0,7). Chạy lại đột quỵ với m = 9: SIMEX, NPMLE, gắn cờ, W theo tam phân vị Ê và theo tầng hồi sức. Phân tích chính, nhồi máu cơ tim và viêm phổi có cùng m theo cả hai quy tắc.
  (R18, thêm sau khi xem kết quả R11, R12, R14, R17; ghi trước khi chạy) (a) Ở mẫu sàng lọc SIM (ngưỡng 0,25), SIMEX và NPMLE cách nhau 5,2 SE, nên áp dụng bước kiểm tra hiệu chỉnh theo dữ liệu: bootstrap tham số NPMLE (B = 200) và mô phỏng hiệu chỉnh (R = 100, chỉ Ĝ rời rạc, không lồng) trên mẫu này. (b) Mô phỏng hiệu chỉnh cho đột quỵ với m = 9 (quy tắc khuyến nghị, R17), R = 200, Ĝ rời rạc, không lồng. (c) Tỷ lệ số tử vong và tỷ lệ Ê thuộc lượt cấp cứu trong mẫu chính, để giải thích kết quả phân tích chỉ nhập viện cấp cứu. Ghi chú: SIM gồm cả tử vong tại khoa cấp cứu chưa có AIH và người bệnh ngoài SUS, nên c < 1 không nhất thiết là ghi thiếu; ngưỡng 0,25 giữ nguyên.
