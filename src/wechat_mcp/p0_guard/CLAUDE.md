module: src/wechat_mcp/p0_guard/
level: L2
parent: ../../../AGENTS.md
members:
  __init__.py: 子包唯一聚合出口，重导出配置、名单策略、物理只读挂载、巡检雷达、游标、标题缓存与附件取件符号
  __main__.py: 模块直接执行入口，转发至 cli.main 支持 `python -m wechat_mcp.p0_guard`
  allowlist.py: 双模式会话门禁引擎（allowlist 白名单与 denylist 黑名单排除），含 NFKC/符号/截断归一化匹配与 list_recent_chats 过滤
  attachment_scanner.py: 纯本地只读附件扫盘、消息附件线索提取、重名/截断模糊评分与 find_local_attachments 接口
  attachments.py: 本地明文附件三层阶梯取件管线（L1 零点击扫盘、L2 可选单击自下与稳态盯盘、L3 优雅降级 download_pending）
  cli.py: CLI 参数装配、mcp_server.py 极简挂载钩子及独立一次性命令行巡检/扫盘入口
  config.py: CLI 与 WECHAT_MCP_* 环境变量合并解析及 JSON/YAML 双模式策略配置加载器
  cursor_store.py: 确定性消息指纹、滑窗后缀-前缀对齐去重、同分钟相同短消息序号区分、有界窗口裁剪与原子写盘存储
  pinned_radar.py: 红点驱动顶部活跃区多屏巡检（poll_unread_sweep）与置顶单屏预设（poll_pinned_whitelist），含早停、切群限流与 Header 二次校验
  radar_adapter.py: 巡检雷达的可注入 GUI 边界协议（SidebarSweepAdapter）与生产惰性适配层（绝不调用 Cmd+F）
  red_dot_detector.py: 纯 Pillow RGB/HSV 连通域未读数字角标/免打扰小红点识别、头像红噪过滤与锁屏黑屏判定
  server_guard.py: MCPServer 物理只读双重防线（注册层剔除与拦截 + 调度层前置阻断）、双模式名单前置门禁及 P0 只读工具注册
  title_cache.py: 侧边栏截断名与完整 Header 标题持久化映射缓存，含相似度门槛、同名冲突歧义保护与原子 JSON 写盘
  yaml_loader.py: 零依赖 YAML 子集解析器，供 config.py 在无 PyYAML 环境下解析策略文件
protocol: 变更时更新此头部，然后检查 CLAUDE.md
