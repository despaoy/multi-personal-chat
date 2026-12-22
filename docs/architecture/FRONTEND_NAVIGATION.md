# 前端导航与权限

[导航定义](../../src/lib/navigation.ts)统一维护路径、分组、搜索词和管理员标记。普通账号可见以下入口。

| 入口 | 路径 | 用途 |
| --- | --- | --- |
| 角色聊天 | `/chat` | 开始会话、延续关系或从消息创建分支 |
| 我的角色 | `/character-library` | 创建、导入和分享角色 |
| 假想分支 | `/narrative` | 进入独立的剧情分支页面 |

新增页面时同步核对 `navigationItems` 和 `navigationGroups`。搜索结果应遵守相同的可见范围。后端接口仍需独立检查身份与权限。

## 验证

用普通账号分别打开上表中的页面。搜索“分支”应能找到角色聊天和假想分支，搜索“训练”应无结果。管理员账号应能搜索到训练页面。

在仓库根目录使用 Node.js 24 运行 `node --test scripts/test-navigation.mjs`，检查页面覆盖、权限过滤、搜索和子路由。

启动本地前端后，运行 `node scripts/test-navigation-ui.mjs` 验证桌面导航、移动端抽屉和权限跳转。普通账号访问首页应进入 `/chat`，直访 `/training` 应显示“无权访问”。

[浏览器脚本](../../scripts/test-navigation-ui.mjs)使用模拟 API，默认访问 `http://127.0.0.1:5000`。可用 `NAV_TEST_URL` 指定本地地址，`NAV_TEST_PLAYWRIGHT` 指定 Playwright 模块路径，`NAV_TEST_BROWSER` 指定浏览器可执行文件。
