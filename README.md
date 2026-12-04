# Undervisited Radar

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Entry](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/haihaiyuchi-code/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/haihaiyuchi-code/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

读一份 Roblox 游戏快照，找出最可能在 30 天内突破 100,000 访问量的冷门游戏（当前访问量低于 25,000 的才算）。程序是纯标准库 Python：先给每个符合条件的游戏打一个突破概率——看它最近的日活有多高、后半段是不是比前半段更强、收藏占比和平均游玩时长这些留存信号、以及最近几天是稳步爬升还是昙花一现的单日尖峰；再从全平台的涨势判断这是病毒周、普通周、安静周还是无突破周，据此决定名单该有多长、甚至该不该交空名单。名单按期望 DCG 分数截断，宁短勿长，只放把握高的。输入是 `/input/<id>.in`，输出是 `/output/<id>.out`，两次运行结果字节完全相同。
