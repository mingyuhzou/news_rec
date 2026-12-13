import os
from config.common import cfg as common_config
from config.generate_code import cfg as generate_code
from config.generate_sid import cfg as rq_ave
cfg={
    # 训练与推理通用设置
    'batch_size': 288,  # 每卡训练 batch
    'infer_size': 64,   # 每卡评估 batch；beam search 更占显存
    'num_epochs': 5,  # 训练轮数；首轮和末轮结束后评估
    'lr': 1e-4,  # 优化器的学习率
    'device': 'cuda',  # 运行设备 (cuda 或 cpu)
    'seed': 2025,  # 随机种子，确保实验可重复性
    'early_stop': 10,  # 早停法耐心值（连续多少个 epoch 指标不提升则停止）

    # 模型架构参数 (Transformer/T5 相关)
    'num_layers': 4,  # 编码器层数
    'num_decoder_layers': 4,  # 解码器层数
    'd_model': 256,  # 隐藏层维度
    'd_ff': 1024,  # 前馈网络 (FFN) 的维度
    'num_heads': 4,  # 多头注意力机制的头数
    'd_kv': 64,  # Key 和 Value 向量的维度
    'dropout_rate': 0.1,  # Dropout 概率
    'vocab_size': 1026,  # 4 * 256 SID token + PAD/EOS
    'pad_token_id': 0,  # 填充 Token 的 ID
    'eos_token_id': 1,  # 序列结束 Token 的 ID
    'feed_forward_proj': 'relu',  # 前馈层激活函数类型

    # 数据与序列处理
    'max_len': 50,  # 最多保留最近 50 篇历史新闻（200 个 SID token）
    'dataset_path': common_config['data_path'],  # 数据集 parquet 文件路径
    'code_path':generate_code['output_file'],  # 物品编码映射文件路径
    'mode': 'train',  # 运行模式: 'train' 或 'evaluation'
    'code_len':len(rq_ave['num_emb_list'])+1,

    'sid_method':rq_ave['sid_method'],
    # 生成与评估
    'beam_size': 32,  # 束搜索 (Beam Search) 的大小

    # 文件保存与日志
    'log_path': os.path.join(common_config['log_dir'],'tiger.log'),  # 日志保存路径
    'save_path':os.path.join(common_config["data_path"],"ckpt/tiger.pth"),  # 模型检查点保存路径
    'model_name':'T5',
}
