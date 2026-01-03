set -ex 
nohup pytest -s test_merge_attn_states.py > logs/merge_attn_test_$(date +%Y%m%d_%H%M%S).log 2>&1 &
