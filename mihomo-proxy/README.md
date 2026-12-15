# 49 服务器 Mihomo 代理说明

本文对应主机 `10.246.63.49`（SSH 端口 `22049`）上的代理部署。

## 当前状态

- 程序：Mihomo Meta `v1.19.35`，Linux ARM64
- 程序位置：`/opt/mihomo/bin/mihomo`
- 配置目录：`/opt/mihomo/config`
- 原始订阅配置：`/opt/mihomo/config/source.yaml`
- 运行配置：`/opt/mihomo/config/config.yaml`
- 日志目录：`/opt/mihomo/logs`
- PID 文件：`/opt/mihomo/run/mihomo.pid`
- HTTP 代理：`127.0.0.1:7890`
- 控制接口：`127.0.0.1:9090`
- 当前模式：规则模式，TUN 关闭

配置文件和订阅内容含节点凭据，权限必须保持为 `600`，不要提交到代码仓库。

## 连接服务器

在能够访问该内网的机器上执行：

```bash
ssh -p 22049 root@10.246.63.49
```

## 检查代理是否正在运行

```bash
test -f /opt/mihomo/run/mihomo.pid &&
  ps -p "$(cat /opt/mihomo/run/mihomo.pid)" \
    -o pid=,etime=,comm=,args=
```

检查本地监听端口：

```bash
ss -ltnp | grep -E ':7890|:9090'
```

正常应看到 Mihomo 监听：

```text
127.0.0.1:7890
127.0.0.1:9090
```

检查程序和配置：

```bash
/opt/mihomo/bin/mihomo -v
/opt/mihomo/bin/mihomo -t \
  -d /opt/mihomo/config \
  -f /opt/mihomo/config/config.yaml
```

## 启动代理

如果代理没有运行，执行：

```bash
mkdir -p /opt/mihomo/logs /opt/mihomo/run

nohup /opt/mihomo/bin/mihomo \
  -d /opt/mihomo/config \
  -f /opt/mihomo/config/config.yaml \
  >> /opt/mihomo/logs/mihomo.log 2>&1 &

echo $! > /opt/mihomo/run/mihomo.pid
sleep 2
```

注意：重启前先确认旧进程是否还在，避免重复启动。

## 停止代理

```bash
if test -s /opt/mihomo/run/mihomo.pid; then
  pid=$(cat /opt/mihomo/run/mihomo.pid)
  kill "$pid" 2>/dev/null || true
  rm -f /opt/mihomo/run/mihomo.pid
fi
```

不要使用按进程名批量 `kill -9` 的方式停止代理。

## 重启代理

先执行“停止代理”，再执行“启动代理”。推荐先校验配置，再启动：

```bash
/opt/mihomo/bin/mihomo -t \
  -d /opt/mihomo/config \
  -f /opt/mihomo/config/config.yaml
```

只有配置校验通过后再启动。

## Shell 默认代理

`/root/.bashrc` 中已设置默认代理，并配置了内网直连例外。仓库中的参考副本为 [`bashrc.proxy`](./bashrc.proxy)：

```bash
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"
export no_proxy="localhost,127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,.huawei.com,.local"
export NO_PROXY="$no_proxy"
```

代理变量覆盖大多数命令行工具，Git 也已配置全局代理：

```bash
git config --global --get http.proxy
git config --global --get https.proxy
```

新登录的 shell 会默认使用代理。已经打开的旧 shell 需要重新登录，或手工加载：

```bash
source /root/.bashrc
```

## 临时关闭或绕过代理

仅对当前命令禁用代理：

```bash
env -u http_proxy -u https_proxy \
    -u HTTP_PROXY -u HTTPS_PROXY \
    git pull
```

对当前 shell 临时关闭：

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
```

内网地址、本机和 `*.huawei.com` 已在 `no_proxy` 中，不会默认进入代理。

## 验证代理

当前订阅中的 `ali REALITY TCP 443` 节点在 49 上实测可以访问 GitHub；`US REALITY TCP 443` 在当前时段不稳定。若代理端口正常但 HTTPS 访问失败，先检查 `VPN` 分组当前选择的节点：

```bash
secret=$(cat /opt/mihomo/config/controller-secret)
curl -sS -H "Authorization: Bearer $secret" \
  http://127.0.0.1:9090/proxies/VPN |
  jq '{now, all}'
```

如需切换到 `ali REALITY TCP 443`：

```bash
secret=$(cat /opt/mihomo/config/controller-secret)
curl -sS -X PUT \
  -H "Authorization: Bearer $secret" \
  -H "Content-Type: application/json" \
  --data-binary '{"name":"ali REALITY TCP 443"}' \
  http://127.0.0.1:9090/proxies/VPN
```

切换后确认生效：

```bash
curl -sS -H "Authorization: Bearer $secret" \
  http://127.0.0.1:9090/proxies/VPN |
  jq -r .now
```

验证 GitHub 是否通过代理可访问：

```bash
curl -x http://127.0.0.1:7890 \
  -I --connect-timeout 10 --max-time 20 \
  https://github.com
```

验证 Git：

```bash
env | grep -iE '^(http|https|all|no)_proxy='
git config --global --get-regexp '^(http|https).*proxy'
git -C /root/work/Task pull --dry-run
```

## 查看日志

```bash
tail -f /opt/mihomo/logs/mihomo.log
```

配置校验日志：

```bash
cat /opt/mihomo/logs/config-test.log
```

## 更新订阅配置

如果重新下载了订阅，不要直接覆盖正在运行的配置。建议：

1. 先把新文件保存为 `/opt/mihomo/config/source.yaml`，权限设为 `600`。
2. 按需要保留 `external-controller: 127.0.0.1:9090`、`mixed-port: 7890`、`allow-lan: false` 和 `tun.enable: false`。
3. 用 `mihomo -t` 校验新配置。
4. 校验通过后再重启。

