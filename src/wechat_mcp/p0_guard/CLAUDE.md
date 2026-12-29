module: src/wechat_mcp/p0_guard/
level: L2
parent: ../../../AGENTS.md
members:
  __init__.py: 子包唯一聚合出口，重导出配置、名单策略、物理只读挂载、两阶段巡检雷达、游标、标题缓存与附件取件符号
  __main__.py: 模块直接执行入口，转发至 cli.main 支持 `python -m wechat_mcp.p0_guard`
  allowlist.py: 双模式会话门禁引擎（allowlist/denylist），强化完整 Header 绝对否决权、中英内置别名等价、错误候选与预览防泄露过滤
  attachment_scanner.py: 纯本地只读附件扫盘与评分器，强制结构化文件卡线索、年月目录优先、访问预算/超时截断与双 stat 哈希校验
  attachments.py: 本地明文附件三层阶梯取件管线，含 dry_run 零点击、未知大小保护、点击前基线比对、服务端共享冷却与单条异常隔离
  cli.py: CLI 参数装配、mcp_server.py 极简挂载钩子、环境变量自动挂载工厂与严格非 0 退出码一次性 CLI 入口
  config.py: 严格单语义配置加载层，校验 Schema/路径隔离/只读画像（strict|compat）并合并 CLI 与 WECHAT_MCP_* 环境变量
  cursor_store.py: 确定性消息指纹游标存储层，含跨进程 flock、损坏文件隔离、显式滑窗缺口/歧义上报与两阶段后置原子提交
  pinned_radar.py: 两阶段红点巡检编排引擎，严格串行化「选行→读 Header→Header 绝对鉴权→读正文→安全附件→后置原子提交」
  radar_adapter.py: 可注入两阶段 GUI 边界协议（SidebarSweepAdapter）与对齐上游真实 3 元组/Rect/screen_x 契约的生产适配层
  red_dot_detector.py: 纯 Pillow RGB/HSV 连通域角标检测（支持 1x/2x 与亮暗模式、严格外沿突出规则零头像红噪误报）及锁屏判定
  server_guard.py: MCPServer 双重防线挂载层，执行 strict/compat 只读画像裁剪、客户端防提权锁死、GUI 锁/取消/共享冷却接入与 is_error=True 协议报错
  title_cache.py: 原子落盘（含父目录 fsync）、跨进程 flock、损坏文件隔离与截断名↔完整 Header 映射缓存
  yaml_loader.py: 单一语义严格 JSON/YAML 解析器，支持同级序列与转义引号，拒绝重复键、Tab 缩进与未消费尾部
protocol: 变更时更新此头部，然后检查 CLAUDE.md
