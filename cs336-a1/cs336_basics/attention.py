import math

import torch


from torch import nn
from cs336_basics.linear import Linear
from cs336_basics.rope import RotaryPositionalEmbedding
from cs336_basics.softmax import softmax


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
):
    dk = Q.shape[-1]
    K_T = K.transpose(-2,-1)

    QK = Q @ K_T
    value_matrix = QK/math.sqrt(dk)

    if mask is not None:
        condition = ~mask
        value_matrix = value_matrix.masked_fill(condition,float("-inf"))

    sm_value = softmax(value_matrix,-1)

    result = sm_value @ V
    return result

class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if num_heads>0 and d_model>0:
        # 检查参数，保存配置。
            self.d_model = d_model
            self.num_heads = num_heads
            if d_model%num_heads==0:
                self.head_dim = d_model // num_heads
            else:
                raise ValueError("The value of d_model should be divisible by num_heads.")

            self.rope = rope
            # 创建四个独立的 Linear。
            self.q_proj = Linear(d_model,d_model,device=device,dtype=dtype)
            self.k_proj = Linear(d_model,d_model,device=device,dtype=dtype)
            self.v_proj = Linear(d_model,d_model,device=device,dtype=dtype)
            self.output_proj = Linear(d_model,d_model,device=device,dtype=dtype)
            # 保存可选的 RoPE 对象。
            pass
        else:
            raise ValueError("The value of header numbers and model dimensions should be positive.")

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Attention milestone：forward 按下面 1–9 步组织计算。
        # 记号：T = token 数，H = num_heads，D = d_model，Dh = head_dim。
        # D = H * Dh；... 表示前面的任意批量维度，例如 batch。
        # 整个模块的输入、最终输出都应为 (..., T, D)。

        # 【1/9：Q/K/V 投影】从同一个输入 x 分别计算查询、键和值。
        # self.q_proj 等是自己实现的 Linear 对象，调用会执行 Linear.forward。
        # 本项目的 Linear 没有 bias，内部使用 x @ weight.T。
        # 三个投影各做一次矩阵乘法，同时得到全部头的特征。
        # 输入 x：(..., T, D)；输出 Q、K、V 各为 (..., T, D)。
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # 【2/9：拆头】将投影后的 D 个特征分成 H 组，每组 Dh 个特征。
        # Tensor.unflatten 是 PyTorch 张量方法；-1 指定拆分最后一维。
        # (..., T, D) -> (..., T, H, Dh)，只改变分组形状，不改变数值。
        Q = Q.unflatten(-1,(self.num_heads,self.head_dim))
        K = K.unflatten(-1,(self.num_heads,self.head_dim))
        V = V.unflatten(-1,(self.num_heads,self.head_dim))

        # 【3/9：把头维度移到 token 维度前】为各头独立计算注意力准备形状。
        # Tensor.transpose 交换指定两维；-3 是倒数第三维，-2 是倒数第二维。
        # (..., T, H, Dh) -> (..., H, T, Dh)。
        # 此后 H 与前面的 batch 一样，作为独立计算的批量维度。
        Q = Q.transpose(-3,-2)
        K = K.transpose(-3, -2)
        V = V.transpose(-3, -2)

        # 【4/9：可选 RoPE】为每个头的 Q、K 注入 token 序号信息，V 保持原样。
        # self.rope 是传入的 RoPE 对象或 None；对象的 d_k 应等于 Dh。
        # 调用该对象会执行已有的 RotaryPositionalEmbedding.forward。
        # 旋转前后 Q、K 形状均为 (..., H, T, Dh)。
        if self.rope is not None:
            # 没有提供 token 序号时，默认使用 0、1、...、T-1。
            # torch.arange 是 PyTorch 函数，生成指定范围的张量。
            # 这里的整数序号用于查 RoPE 表；device 保证序号与输入在同一设备。
            if token_positions is None:
                token_positions = torch.arange(
                    x.shape[-2],
                    dtype=torch.long,
                    device=x.device,
                )
            # 假设：
            # x：(2, 3, 8)
            # x.shape[-2] 得到 token 数量 3。
            # torch.arange(3, dtype=torch.long, device=x.device)
            # 得到：
            # [0, 1, 2]
            # 在 token 维度前增加长度为 1 的维度，
            # 让各个头共用相同的 token 序号。
            # Tensor.unsqueeze 是张量方法，不改变数值，只增加长度为 1 的维度。
            # 序号 (T,) -> (1, T)；序号 (B, T) -> (B, 1, T)。
            # 查出的 cos、sin 系数就可以沿头维度广播。
            rope_positions = token_positions.unsqueeze(-2)
            # 调用已有 RoPE 模块，分别旋转 Q、K。
            Q = self.rope(Q, rope_positions)
            K = self.rope(K, rope_positions)

        # 【5/9：创建因果 mask】允许每个 token 关注自己和前面的 token。
        # 这一步在 RoPE 的 if 外：无论是否使用 RoPE，都要限制未来信息。
        # x.shape 是张量形状属性，倒数第二维是 token 数量 T。
        num_T= x.shape[-2]
        # torch.ones 是 PyTorch 函数；创建 (T, T) 的全 True 布尔张量。
        # 行对应 Query token，列对应 Key token；device 与输入保持一致。
        all_allowed = torch.ones(
            num_T,
            num_T,
            dtype=torch.bool,
            device=x.device,
        )
        # torch.tril 是 PyTorch 函数：保留主对角线及下方，上方变为 False。
        # True 表示允许关注，False 表示禁止关注；mask 形状保持 (T, T)。
        # 这张表会广播给所有 batch、所有头，不需要手动复制 H 份。
        # T=3 时：[[True, False, False], [True, True, False], [True, True, True]]。
        mask = torch.tril(all_allowed)

        # 【6/9：计算各头注意力】调用本文件已有的注意力函数。
        # 传入当前 Q、K、V 和因果 mask，各头独立进行匹配、Softmax 和 V 加权。
        # 输入 Q、K、V：(..., H, T, Dh)，mask：(T, T)。
        # 预期返回 head_output：(..., H, T, Dh)；这是所有头的输出张量。
        head_output = scaled_dot_product_attention(Q,K,V,mask=mask)
        # 【7/9：把头维度移回 token 后面】为同一 token 的各头拼接做准备。
        # 交换倒数第三维与倒数第二维：(..., H, T, Dh) -> (..., T, H, Dh)。
        # 此时同一个 token 的 H 个头排在一起，前面的批量维度保持原样。
        head_output = head_output.transpose(-3,-2)
        # 【8/9：合头】合并最后两维 H 和 Dh，恢复完整特征数 D。
        # Tensor.flatten(start_dim=-2) 从倒数第二维开始合并到最后一维。
        # (..., T, H, Dh) -> (..., T, D)，其中 H * Dh = D。
        # 数值和元素先后顺序不变；要先完成第 7 步，避免把 T 与 Dh 合并。
        head_output = head_output.flatten(-2)
        # 【9/9：输出投影并返回】将合头结果交给 self.output_proj。
        # 该 Linear 对各头拼接的信息做可学习的线性组合，输入输出均为 (..., T, D)。
        # 返回计算结果 output；self.output_proj 本身应始终保留为 Linear 子模块。
        output = self.output_proj(head_output)
        return output
