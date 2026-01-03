# mooncake_config.py
import json
import os
from typing import Dict


class MooncakeConfig:
    """Mooncake 配置管理器"""

    DEFAULT_CONFIG = {
        "environment": {
            "mode": "simulation",  # simulation, development, production
            "is_wsl2": True,
            "has_rdma": False
        },
        "transfer": {
            "bandwidth_gb_per_s": 10.0,
            "simulate_rdma": True,
            "timeout_seconds": 30,
            "max_retries": 3
        },
        "pd_mode": {
            "prefill_node": "localhost",
            "decode_node": "localhost",
            "kv_cache_format": "torch",
            "compression_enabled": False
        },
        "logging": {
            "level": "INFO",
            "file": "mooncake_simulator.log"
        }
    }

    @classmethod
    def load_config(cls, config_path: str = None) -> Dict:
        """加载配置"""
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"加载配置失败: {e}")

        # 检测环境
        config = cls.DEFAULT_CONFIG.copy()

        # 检测 WSL2
        try:
            with open('/proc/version', 'r') as f:
                version_info = f.read().lower()
                if 'microsoft' in version_info or 'wsl' in version_info:
                    config['environment']['is_wsl2'] = True
                    config['environment']['has_rdma'] = False
                    config['transfer']['bandwidth_gb_per_s'] = 10.0
        except:
            pass

        # 检测 GPU
        try:
            import torch
            if torch.cuda.is_available():
                config['environment']['has_gpu'] = True
            else:
                config['environment']['has_gpu'] = False
        except:
            config['environment']['has_gpu'] = False

        return config

    @classmethod
    def save_config(cls, config: Dict, config_path: str):
        """保存配置"""
        try:
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            print(f"✓ 配置保存到: {config_path}")
        except Exception as e:
            print(f"✗ 保存配置失败: {e}")


# 使用示例
if __name__ == "__main__":
    # 加载配置
    config = MooncakeConfig.load_config()
    print("当前配置:")
    print(json.dumps(config, indent=2))

    # 保存配置
    MooncakeConfig.save_config(config, "mooncake_config.json")

