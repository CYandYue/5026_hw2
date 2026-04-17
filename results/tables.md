# Accuracy By Model And Prompt

| model                   | prompt_type       |   correct |
|:------------------------|:------------------|----------:|
| Qwen2.5-VL-32B-Instruct | bbox              |  0.666667 |
| Qwen2.5-VL-32B-Instruct | blur_reverse_mask |  0.666667 |
| Qwen2.5-VL-32B-Instruct | none              |  0.666667 |
| Qwen2.5-VL-32B-Instruct | point             |  1        |
| chatgpt-4o-latest       | bbox              |  0.333333 |
| chatgpt-4o-latest       | blur_reverse_mask |  1        |
| chatgpt-4o-latest       | none              |  1        |
| chatgpt-4o-latest       | point             |  1        |

# Response Matrix

| task_id               | target_label       | size_class   | prompt_type       | model                   | answer                    |   correct |
|:----------------------|:-------------------|:-------------|:------------------|:------------------------|:--------------------------|----------:|
| t1_condiment_packets  | condiment packets  | small        | bbox              | Qwen2.5-VL-32B-Instruct | packets of coffee creamer |         0 |
| t1_condiment_packets  | condiment packets  | small        | bbox              | chatgpt-4o-latest       | Candy wrappers            |         0 |
| t1_condiment_packets  | condiment packets  | small        | blur_reverse_mask | Qwen2.5-VL-32B-Instruct | ketchup packet            |         1 |
| t1_condiment_packets  | condiment packets  | small        | blur_reverse_mask | chatgpt-4o-latest       | Red condiment packets     |         1 |
| t1_condiment_packets  | condiment packets  | small        | none              | Qwen2.5-VL-32B-Instruct | stack of papers           |         0 |
| t1_condiment_packets  | condiment packets  | small        | none              | chatgpt-4o-latest       | Red condiment packets     |         1 |
| t1_condiment_packets  | condiment packets  | small        | point             | Qwen2.5-VL-32B-Instruct | red packet                |         1 |
| t1_condiment_packets  | condiment packets  | small        | point             | chatgpt-4o-latest       | Ketchup packets           |         1 |
| t2_red_plate          | red plate          | medium       | bbox              | Qwen2.5-VL-32B-Instruct | red plate                 |         1 |
| t2_red_plate          | red plate          | medium       | bbox              | chatgpt-4o-latest       | Red bowl                  |         0 |
| t2_red_plate          | red plate          | medium       | blur_reverse_mask | Qwen2.5-VL-32B-Instruct | red plate                 |         1 |
| t2_red_plate          | red plate          | medium       | blur_reverse_mask | chatgpt-4o-latest       | Red plates                |         1 |
| t2_red_plate          | red plate          | medium       | none              | Qwen2.5-VL-32B-Instruct | red plate                 |         1 |
| t2_red_plate          | red plate          | medium       | none              | chatgpt-4o-latest       | Red plates                |         1 |
| t2_red_plate          | red plate          | medium       | point             | Qwen2.5-VL-32B-Instruct | red plate                 |         1 |
| t2_red_plate          | red plate          | medium       | point             | chatgpt-4o-latest       | Red plate                 |         1 |
| t3_blue_recycling_bin | blue recycling bin | large        | bbox              | Qwen2.5-VL-32B-Instruct | blue trash can            |         1 |
| t3_blue_recycling_bin | blue recycling bin | large        | bbox              | chatgpt-4o-latest       | Blue trash can            |         1 |
| t3_blue_recycling_bin | blue recycling bin | large        | blur_reverse_mask | Qwen2.5-VL-32B-Instruct | blue cup                  |         0 |
| t3_blue_recycling_bin | blue recycling bin | large        | blur_reverse_mask | chatgpt-4o-latest       | Blue trash bin            |         1 |
| t3_blue_recycling_bin | blue recycling bin | large        | none              | Qwen2.5-VL-32B-Instruct | blue trash bin            |         1 |
| t3_blue_recycling_bin | blue recycling bin | large        | none              | chatgpt-4o-latest       | Blue recycling bin        |         1 |
| t3_blue_recycling_bin | blue recycling bin | large        | point             | Qwen2.5-VL-32B-Instruct | blue trash bin            |         1 |
| t3_blue_recycling_bin | blue recycling bin | large        | point             | chatgpt-4o-latest       | Blue recycling bin        |         1 |
