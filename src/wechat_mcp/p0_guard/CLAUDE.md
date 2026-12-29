module: p0_guard/
level: L2
parent: ../CLAUDE.md
members:
  __init__.py: p0_guard 独立外挂子包公共出口，聚合配置、名单策略、全局跨进程 GUI 锁、MCP 守卫、巡检雷达与三层附件归属 API
  __main__.py: 支持 `python -m wechat_mcp.p0_guard` 独立命令行运行入口
  allowlist.py: 双模式名单门禁引擎，加载期跨索引冲突校验，强制非截断精确 Header 否决权与字段白名单防泄露过滤
  anchored_fs.py: 固定根目录 dir_fd 的只读文件系统原语层，提供 O_NOFOLLOW 沿树遍历、双 fstat 哈希与按群相对子目录解析
  attachment_guard.py: MCP 与 CLI 统一的本地附件会话归属守卫，强制 shared 根 verified_card_id 校验、per-chat 子目录隔离与时间窗上限
  attachment_scanner.py: 本地明文附件线索解析、评分与纯本地只读扫描器，执行超窗硬过滤与超时截断显式上报
  attachments.py: 本地明文附件三层阶梯取件（L1/L2/L3）管线，执行端到端 AnchoredRoot dir_fd 扫盘与不完整扫描/基线 L3 降级
  cli.py: 命令行参数、延迟校验环境变量挂载工厂及共用全局跨进程 GUI 互斥锁与附件归属守卫的一次性 CLI 入口
  compat_executor.py: compat 只读模式执行器与客户端限额校验器，工作线程离循环执行、零 Cmd+F、严拒截断请求与 get_chat_info 二次身份核验
  config.py: 严格单语义配置加载层，逐源校验 mode 与 allow_empty_denylist 透传、有限数与 offset/附件布局硬约束
  cursor_store.py: 增量消息游标与已核验文件卡存储层，持久化并按 message_id 对齐、跨进程 flock 逐键合并与坏文件去重隔离
  gui_lock.py: 全局唯一进程内+跨进程 GUI 互斥锁中心，独立于 state_file、同线程可重入计数与非阻塞可取消 flock 轮询
  pinned_radar.py: 两阶段红点巡检编排引擎，默认挂载全局跨进程 GUI 互斥锁、登记已核验文件卡凭证、页>=2 显式报错不提交与后置原子提交
  radar_adapter.py: 生产级上游适配器，读取上游真实头像字段、稳健置顶区分、实时点击前唯一重定位与 OS 锁屏/黑屏区分
  red_dot_detector.py: 侧边栏红点/数字角标视觉检测器，结合真实头像矩形外沿判定过滤头像内嵌红圆并支持亮暗模式及 1x/2x
  server_guard.py: MCPServer 双重防线挂载层，strict/compat 裁剪、compat 离事件循环调度、全局 GUI 锁串行与统一结构化错误
  title_cache.py: 截断侧边栏名与完整 Header 映射缓存，提供跨进程 flock 逐键合并、单调 ambiguous 标志与坏 UTF-8 去重隔离
  yaml_loader.py: 严格单语义 JSON/YAML 解析器，拒绝单引号尾随垃圾、空内联数组项、重复键、Tab 缩进与未消费尾部
protocol: 变更时更新此头部，然后检查 CLAUDE.md
