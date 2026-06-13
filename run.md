# Lệnh chạy đánh giá freq prior (multi-seed)

Tất cả ở **baseline hyperparams** (lr 0.005 / dropout 0.25 / epochs 20 — default, không truyền), `--patience 3`, `--freq_tau 50`, 3 seed (1234/42/2024) mỗi cấu hình.

Mỗi run lấy `t_mrr` (best theo `v_mrr`) → tính **mean ± std** từng cấu hình → so baseline.
Cấu hình freq chỉ thắng khi `mean_freq − mean_base > 2·std`.

---

## Baseline
```bash
for s in 1234 42 2024; do python main.py --n_layer 3 --window_size 15 --gpu 0 --dataset ICEWS14 --model_name TRED_GNN --batch_size 128 --train_mode half --seed $s --patience 3 --tag _base_s$s; done
```

## freq_mlp (3 chiều: s_gnn, s_freq, reached)
```bash
for s in 1234 42 2024; do python main.py --n_layer 3 --window_size 15 --gpu 0 --dataset ICEWS14 --model_name TRED_GNN --batch_size 128 --train_mode half --seed $s --patience 3 --freq_mlp --freq_tau 50 --tag _mlp3_s$s; done
```

## freq_mlp + fmax
```bash
for s in 1234 42 2024; do python main.py --n_layer 3 --window_size 15 --gpu 0 --dataset ICEWS14 --model_name TRED_GNN --batch_size 128 --train_mode half --seed $s --patience 3 --freq_mlp --freq_feats max --freq_tau 50 --tag _mlpmax_s$s; done
```

## freq_mlp + fsum
```bash
for s in 1234 42 2024; do python main.py --n_layer 3 --window_size 15 --gpu 0 --dataset ICEWS14 --model_name TRED_GNN --batch_size 128 --train_mode half --seed $s --patience 3 --freq_mlp --freq_feats sum --freq_tau 50 --tag _mlpsum_s$s; done
```

## freq_mlp + fmax + fsum
```bash
for s in 1234 42 2024; do python main.py --n_layer 3 --window_size 15 --gpu 0 --dataset ICEWS14 --model_name TRED_GNN --batch_size 128 --train_mode half --seed $s --patience 3 --freq_mlp --freq_feats max sum --freq_tau 50 --tag _mlpms_s$s; done
```

---

## Thứ tự gợi ý
1. `Baseline` + `freq_mlp (3 chiều)` trước (6 run) → xem có tín hiệu dương không.
2. Nếu có → quét tiếp các biến thể feats.

## Tham số baseline (README + default argparse)
| tham số | giá trị |
|---|---|
| n_layer | 3 |
| window_size | 15 |
| batch_size | 128 |
| train_mode | half |
| lr | 0.005 (default) |
| dropout | 0.25 (default) |
| epochs | 20 (default) |
| hidden_dim | 64 |
| attention_dim | 5 |
| lamb | 0.00012 |
| act | idd |
| time_dim | 16 |
| max_global_window_size | 5000 |

Kết quả mỗi run: `results/TRED_GNN/L3<tag>/ICEWS14/<datetime>/best_result.json`
