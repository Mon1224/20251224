# -*- coding: utf-8 -*-
"""AgentHub 基线/优化评测脚本。

采集：
- F1 自动化测试通过率（mvn test + surefire XML）
- F2 端到端冒烟链路
- R1/R2 读性能（Agent 列表 / 详情，20 并发 × 10s，keep-alive）
- W1 秒杀（库存 150，200 用户并发 50）
- W2 登录（20 并发 × 100 次）
- W3 社区写（20 并发 × 60 次：发布+点赞+收藏）
- A1 系统助手任务端到端（3 次真实模型调用）
- G1/G2 RAG 文档解析耗时 + 检索延迟
- S1 后端进程内存/线程

用法：
  python evaluate.py --label baseline
  python evaluate.py --label optimized --skip-tests
"""
import argparse
import datetime
import glob
import http.client
import json
import os
import queue
import random
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

EVAL_ROOT = os.path.dirname(os.path.abspath(__file__))
AGENTHUB_ROOT = os.path.dirname(EVAL_ROOT)
BACKEND_DIR = os.path.join(AGENTHUB_ROOT, 'agenthub-backend')
REPORT_DIR = os.path.join(EVAL_ROOT, 'reports')
TMP_DIR = os.path.join(REPORT_DIR, 'tmp')
JAVA_HOME = os.path.join(AGENTHUB_ROOT, 'tools', 'jdk-21.0.13.1+2')
JAVA_BIN = os.path.join(JAVA_HOME, 'bin', 'java.exe')
MYSQL = r'D:\MySQL\bin\mysql.exe'
MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD', '')
HOST, PORT = '127.0.0.1', 8081
BASE = f'http://{HOST}:{PORT}'
REDIS_PASSWORD = os.environ.get('REDIS_PASSWORD', '')
SECKILL_PACKAGE_ID = 2
SECKILL_STOCK = 150
SECKILL_REQUESTS = 200
SECKILL_THREADS = 50


# ---------------------------------------------------------------- 基础工具

def now_iso():
    return datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')


def random_phone():
    return '137' + ''.join(str(random.randint(0, 9)) for _ in range(8))


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


class HttpClient:
    """keep-alive HTTP 客户端（每线程一个）"""

    def __init__(self):
        self.conn = None

    def _ensure(self):
        if self.conn is None:
            self.conn = http.client.HTTPConnection(HOST, PORT, timeout=60)
        return self.conn

    def request(self, method, path, body=None, headers=None):
        h = dict(headers or {})
        if body is not None and 'Content-Type' not in h:
            h['Content-Type'] = 'application/json'
        for attempt in range(2):
            try:
                conn = self._ensure()
                conn.request(method, path, body=body, headers=h)
                resp = conn.getresponse()
                raw = resp.read()
                return resp.status, raw
            except (http.client.HTTPException, OSError):
                self.close()
                if attempt == 1:
                    raise

    def close(self):
        if self.conn:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None


def http_json(method, path, payload=None, token=None, client=None):
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {}
    if token:
        headers['authorization'] = token
    if payload is not None:
        headers['Content-Type'] = 'application/json'
    if client is not None:
        status, raw = client.request(method, path, body, headers)
        return status, (json.loads(raw.decode()) if raw else {})
    req = urllib.request.Request(BASE + path, data=body, method=method)
    for k, v in headers.items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
            return resp.status, (json.loads(raw.decode()) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw.decode())
        except Exception:
            return e.code, {'error': raw.decode(errors='replace')[:200]}


def redis_cmd(*args):
    s = socket.create_connection(('127.0.0.1', 6379), timeout=5)
    f = s.makefile('rb')

    def reply():
        line = f.readline()
        t = line[:1]
        if t == b'+':
            return line[1:-2].decode()
        if t == b'-':
            raise RuntimeError(line[1:-2].decode())
        if t == b':':
            return int(line[1:-2])
        if t == b'$':
            n = int(line[1:-2])
            if n == -1:
                return None
            payload = f.read(n)
            f.read(2)
            return payload.decode()
        if t == b'*':
            n = int(line[1:-2])
            return [reply() for _ in range(n)]
        raise RuntimeError('unexpected reply: ' + repr(line))

    def send(cmd_args):
        out = b'*' + str(len(cmd_args)).encode() + b'\r\n'
        for a in cmd_args:
            b = a.encode() if isinstance(a, str) else a
            out += b'$' + str(len(b)).encode() + b'\r\n' + b + b'\r\n'
        s.sendall(out)
        return reply()

    try:
        # 新连接默认先认证
        if not args or str(args[0]).upper() != 'AUTH':
            send(('AUTH', REDIS_PASSWORD))
        return send(args)
    finally:
        s.close()


def mysql_scalar(sql):
    r = subprocess.run([MYSQL, '-uroot', '-p' + MYSQL_PASSWORD, '-N', '-B', '-e', sql],
                       capture_output=True, text=True, timeout=60)
    return r.stdout.strip()


def login(phone=None, client=None):
    phone = phone or random_phone()
    http_json('POST', f'/user/code?phone={phone}', client=client)
    code = redis_cmd('GET', f'login:code:{phone}')
    status, data = http_json('POST', '/user/login', {'phone': phone, 'code': code}, client=client)
    if status != 200 or not data.get('success'):
        raise RuntimeError(f'login failed: {status} {data}')
    return data['data']


def login_bench(client):
    phone = random_phone()
    http_json('POST', f'/user/code?phone={phone}', client=client)
    code = redis_cmd('GET', f'login:code:{phone}')
    status, data = http_json('POST', '/user/login', {'phone': phone, 'code': code}, client=client)
    return status == 200 and bool(data.get('success'))


def prepare_tokens(count):
    tokens = []
    for _ in range(count):
        tokens.append(login())
    return tokens


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p / 100))
    return sorted_vals[idx]


def bench(name, threads, total, worker_fn):
    """并发压测：worker_fn(i, client) 返回 bool（True=成功）"""
    q = queue.Queue()
    for i in range(total):
        q.put(i)
    latencies = []
    failures = []
    success = [0]
    lock = threading.Lock()
    start = time.perf_counter()

    def run():
        client = HttpClient()
        try:
            while True:
                try:
                    i = q.get_nowait()
                except queue.Empty:
                    return
                t0 = time.perf_counter()
                ok = False
                try:
                    ok = worker_fn(i, client)
                except Exception as e:
                    with lock:
                        failures.append(str(e)[:120] or type(e).__name__)
                elapsed = (time.perf_counter() - t0) * 1000
                if ok:
                    with lock:
                        success[0] += 1
                latencies.append(elapsed)
        finally:
            client.close()

    ts = [threading.Thread(target=run) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    duration = time.perf_counter() - start
    latencies.sort()
    return {
        'name': name,
        'requests': total,
        'success': success[0],
        'failed': total - success[0],
        'failures': failures[:5],
        'duration_s': round(duration, 2),
        'qps': round(total / duration, 1) if duration > 0 else 0,
        'avg_ms': round(sum(latencies) / len(latencies), 1) if latencies else 0,
        'p50_ms': round(percentile(latencies, 50), 1),
        'p95_ms': round(percentile(latencies, 95), 1),
        'p99_ms': round(percentile(latencies, 99), 1),
        'max_ms': round(latencies[-1], 1) if latencies else 0,
    }


# ---------------------------------------------------------------- 功能评测

def functional_tests():
    env = os.environ.copy()
    env['JAVA_HOME'] = JAVA_HOME
    env['PATH'] = os.path.join(JAVA_HOME, 'bin') + os.pathsep + env.get('PATH', '')
    start = time.perf_counter()
    proc = subprocess.run(['mvn.cmd', '-B', 'test'], cwd=BACKEND_DIR,
                          capture_output=True, text=True, timeout=1200, env=env)
    duration = time.perf_counter() - start
    total = passed = failed = 0
    suites = []
    for f in glob.glob(os.path.join(BACKEND_DIR, 'target', 'surefire-reports', 'TEST-*.xml')):
        try:
            root = ET.parse(f).getroot()
        except Exception:
            continue
        t = int(root.get('tests', '0'))
        f_ = int(root.get('failures', '0'))
        e_ = int(root.get('errors', '0'))
        total += t
        failed += f_ + e_
        passed += t - f_ - e_
        suites.append({'name': root.get('name', ''), 'tests': t, 'failures': f_ + e_})
    return {
        'command': 'mvn test',
        'exit_code': proc.returncode,
        'duration_s': round(duration, 1),
        'total': total,
        'passed': passed,
        'failed': failed,
        'suites': suites,
        'stdout_tail': proc.stdout[-800:] if proc.returncode != 0 else '',
    }


def e2e_smoke(skip_ai=False):
    """核心业务端到端：登录 → 签到 → 钱包 → 市场 → 发布/点赞/收藏 → 订单支付 → AI → RAG"""
    steps = []
    ok = True

    def step(name, fn):
        nonlocal ok
        try:
            result = fn()
            steps.append({'step': name, 'ok': True, 'detail': result})
            return result
        except Exception as e:
            ok = False
            steps.append({'step': name, 'ok': False, 'error': str(e)[:200]})
            return None

    token = step('login', lambda: login())
    if not token:
        return {'ok': False, 'steps': steps}

    def sign():
        st, d = http_json('POST', '/user/sign', token=token)
        assert st == 200 and d.get('success'), d
        return d.get('data')

    step('sign', sign)

    def wallet():
        st, d = http_json('GET', '/user/wallet', token=token)
        assert st == 200 and d.get('success'), d
        return d.get('data')

    step('wallet', wallet)

    def agent_detail():
        st, d = http_json('GET', '/agent/1', token=token)
        assert st == 200 and d.get('success'), d
        return d.get('data', {}).get('name')

    step('agent-detail(cache)', agent_detail)

    def market():
        st, d = http_json('GET', '/agent/of/type?typeId=1&current=1', token=token)
        assert st == 200 and d.get('success'), d
        return d['data']['total']

    step('agent-market', market)

    def publish_like_collect():
        st, d = http_json('POST', '/workflow', {
            'title': '评测工作流', 'content': '评测用工作流内容', 'images': ''}, token=token)
        assert st == 200 and d.get('success'), d
        wid = d['data']
        for path in (f'/workflow/like/{wid}', f'/workflow/collect/{wid}'):
            st2, d2 = http_json('PUT', path, token=token)
            assert st2 == 200 and d2.get('success'), d2
        return wid

    step('workflow-publish-like-collect', publish_like_collect)

    def order_pay():
        st, d = http_json('POST', f'/package-order/1', token=token)
        assert st == 200 and d.get('success'), d
        oid = d['data']
        st2, d2 = http_json('PUT', f'/package-order/pay/{oid}', token=token)
        assert st2 == 200 and d2.get('success'), d2
        return oid

    step('package-order-pay', order_pay)

    def ai_task():
        st, d = http_json('POST', '/ai/session?agentId=1', token=token)
        assert st == 200 and d.get('success'), d
        sid = d['data']
        st, d = http_json('POST', '/ai/task', {'sessionId': sid, 'prompt': '用一句话介绍 AgentHub。'}, token=token)
        assert st == 200 and d.get('success'), d
        tid = d['data']
        deadline = time.time() + 120
        while time.time() < deadline:
            st, d = http_json('GET', f'/ai/task/{tid}', token=token)
            if st == 200 and d.get('success') and d['data'].get('status') in (3, 4, 5):
                assert d['data']['status'] == 3, d['data'].get('errorMessage')
                return (d['data'].get('result') or '')[:60]
            time.sleep(0.5)
        raise RuntimeError('ai task timeout')

    if skip_ai:
        steps.append({'step': 'ai-task', 'ok': True, 'detail': 'skipped (--skip-ai)'})
    else:
        step('ai-task', ai_task)

    def rag():
        doc_path = os.path.join(TMP_DIR, 'e2e-doc.txt')
        with open(doc_path, 'w', encoding='utf-8') as f:
            f.write('评测文档：AgentHub 支持 Token 套餐购买与工作流社区。')
        r = subprocess.run(['curl.exe', '-s', '-X', 'POST', BASE + '/upload/document',
                            '-H', 'authorization: ' + token, '-F', 'file=@' + doc_path],
                           capture_output=True, text=True, timeout=60)
        up = json.loads(r.stdout)
        assert up.get('success'), up
        doc_id = up['data']
        deadline = time.time() + 90
        while time.time() < deadline:
            st, d = http_json('GET', '/upload/document/of/me', token=token)
            doc = next((x for x in d['data'] if x['id'] == doc_id), None)
            if doc and doc['status'] in (3, 4):
                assert doc['status'] == 3, 'document parse failed'
                return doc_id
            time.sleep(0.5)
        raise RuntimeError('document parse timeout')

    step('rag-upload-parse', rag)

    return {'ok': ok, 'steps': steps}


# ---------------------------------------------------------------- 性能压测

def bench_agent_list(tokens):
    def work(i, client):
        st, d = http_json('GET', '/agent/of/type?typeId=1&current=1',
                          token=tokens[i % len(tokens)], client=client)
        return st == 200 and bool(d.get('success'))

    return bench('agent-list', 20, 400, work)


def bench_agent_detail(tokens):
    def work(i, client):
        st, d = http_json('GET', '/agent/1', token=tokens[i % len(tokens)], client=client)
        return st == 200 and bool(d.get('success'))

    return bench('agent-detail', 20, 400, work)


def bench_login(total=100, threads=20):
    return bench('login', threads, total, lambda i, c: login_bench(c))


def bench_seckill(tokens):
    results = {'ok': 0, 'stock_shortage': 0, 'other': 0}
    lock = threading.Lock()

    def work(i, client):
        st, d = http_json('POST', f'/package-order/seckill/{SECKILL_PACKAGE_ID}',
                          token=tokens[i % len(tokens)], client=client)
        with lock:
            if st == 200 and d.get('success'):
                results['ok'] += 1
                return True
            err = str(d.get('error', ''))
            if '库存不足' in err:
                results['stock_shortage'] += 1
            else:
                results['other'] += 1
        return False

    metrics = bench('seckill', SECKILL_THREADS, SECKILL_REQUESTS, work)
    time.sleep(3)  # 等待异步建单落库
    db_stock = int(mysql_scalar(
        f'SELECT stock FROM agenthub.tb_seckill_package WHERE package_id={SECKILL_PACKAGE_ID}') or 0)
    oversold = max(0, results['ok'] - SECKILL_STOCK)
    metrics.update({
        'stock_initial': SECKILL_STOCK,
        'success_orders': results['ok'],
        'stock_shortage': results['stock_shortage'],
        'other_errors': results['other'],
        'db_stock_after': db_stock,
        'oversold': oversold,
    })
    return metrics


def bench_community(tokens, total=60, threads=20):
    def work(i, client):
        token = tokens[i % len(tokens)]
        st, d = http_json('POST', '/workflow', {
            'title': f'评测工作流-{i}', 'content': '压测内容', 'images': ''}, token=token, client=client)
        if st != 200 or not d.get('success'):
            return False
        wid = d['data']
        st, d = http_json('PUT', f'/workflow/like/{wid}', token=token, client=client)
        if st != 200 or not d.get('success'):
            return False
        st, d = http_json('PUT', f'/workflow/collect/{wid}', token=token, client=client)
        return st == 200 and bool(d.get('success'))

    return bench('community-write', threads, total, work)


def bench_ai(times=3):
    token = login()
    latencies = []
    completed = 0
    details = []
    for idx in range(times):
        t0 = time.perf_counter()
        st, d = http_json('POST', '/ai/session?agentId=1', token=token)
        if st != 200 or not d.get('success'):
            details.append({'index': idx, 'error': 'session failed'})
            continue
        sid = d['data']
        st, d = http_json('POST', '/ai/task', {
            'sessionId': sid,
            'prompt': '用一句话介绍 AgentHub 平台，不要调用工具。'}, token=token)
        if st != 200 or not d.get('success'):
            details.append({'index': idx, 'error': 'submit failed'})
            continue
        tid = d['data']
        deadline = time.time() + 180
        status = None
        result = ''
        while time.time() < deadline:
            st, d = http_json('GET', f'/ai/task/{tid}', token=token)
            if st == 200 and d.get('success'):
                status = d['data'].get('status')
                if status in (3, 4, 5):
                    result = d['data'].get('result') or ''
                    break
            time.sleep(0.5)
        latency = (time.perf_counter() - t0) * 1000
        latencies.append(latency)
        if status == 3:
            completed += 1
        details.append({'index': idx, 'status': status, 'latency_ms': round(latency, 1),
                        'result_preview': result[:60]})
    latencies.sort()
    return {
        'name': 'ai-task-e2e',
        'requests': times,
        'completed': completed,
        'avg_ms': round(sum(latencies) / len(latencies), 1) if latencies else 0,
        'p50_ms': round(percentile(latencies, 50), 1),
        'p95_ms': round(percentile(latencies, 95), 1),
        'details': details,
    }


def bench_rag():
    token = login()
    doc_path = os.path.join(TMP_DIR, 'rag-eval-doc.txt')
    with open(doc_path, 'w', encoding='utf-8') as f:
        f.write('AgentHub 评测文档。核心业务：Token 套餐购买、限量抢购、额度冻结与按实际用量结算、'
                '工作流社区发布与收藏。评测关键数据：秒杀库存 150，并发 50。')
    start = time.perf_counter()
    r = subprocess.run(['curl.exe', '-s', '-X', 'POST', BASE + '/upload/document',
                        '-H', 'authorization: ' + token, '-F', 'file=@' + doc_path],
                       capture_output=True, text=True, timeout=60)
    up = json.loads(r.stdout)
    if not up.get('success'):
        return {'ok': False, 'error': up}
    doc_id = up['data']
    ready = False
    while time.perf_counter() - start < 90:
        st, d = http_json('GET', '/upload/document/of/me', token=token)
        doc = next((x for x in d.get('data', []) if x['id'] == doc_id), None)
        if doc and doc['status'] in (3, 4):
            ready = doc['status'] == 3
            break
        time.sleep(0.3)
    parse_ms = round((time.perf_counter() - start) * 1000, 1)

    search_lat = []
    hits = 0
    for _ in range(5):
        t0 = time.perf_counter()
        st, d = http_json('POST', '/ai/knowledge/search', {'query': '秒杀库存是多少'}, token=token)
        search_lat.append((time.perf_counter() - t0) * 1000)
        if st == 200 and d.get('success'):
            hits = len(d.get('data') or [])
    search_lat.sort()

    # 清理评测文档
    try:
        http_json('DELETE', f'/upload/document/{doc_id}', token=token)
    except Exception:
        pass

    return {
        'ok': ready,
        'parse_ms': parse_ms,
        'ready': ready,
        'search_p50_ms': round(percentile(search_lat, 50), 1),
        'search_p95_ms': round(percentile(search_lat, 95), 1),
        'search_hits': hits,
    }


def resource_metrics():
    ps = subprocess.run(
        ['powershell', '-NoProfile', '-Command',
         "$p=Get-Process -Name java -ErrorAction SilentlyContinue | Sort-Object WorkingSet64 -Descending | Select-Object -First 1;"
         "if($p){ \"$($p.Id),$([math]::Round($p.WorkingSet64/1MB,1)),$($p.Threads.Count)\" }"],
        capture_output=True, text=True, timeout=30)
    out = ps.stdout.strip()
    if not out:
        return {}
    parts = out.split(',')
    if len(parts) != 3:
        return {}
    return {'java_pid': int(parts[0]), 'rss_mb': float(parts[1]), 'threads': int(parts[2])}


# ---------------------------------------------------------------- 报告

def build_verdict(report):
    f = report.get('functional', {})
    p = report.get('performance', {})
    verdict = {}

    def check(name, ok, detail):
        verdict[name] = {'ok': bool(ok), 'detail': detail}

    ft = f.get('tests', {})
    check('F1 自动化测试', ft.get('failed') == 0 and ft.get('total', 0) > 0,
          f"{ft.get('passed')}/{ft.get('total')}")
    check('F2 端到端冒烟', f.get('e2e', {}).get('ok') is True, '全链路')
    for key, label in (('agent_list', 'R1 Agent 列表'), ('agent_detail', 'R2 Agent 详情')):
        m = p.get(key, {})
        check(label, m.get('failed') == 0 and m.get('qps', 0) > 0,
              f"QPS={m.get('qps')} P99={m.get('p99_ms')}ms err={m.get('failed')}")
    s = p.get('seckill', {})
    check('W1 秒杀', s.get('oversold') == 0 and s.get('success_orders') == SECKILL_STOCK,
          f"成功={s.get('success_orders')} 超卖={s.get('oversold')} 库存={s.get('db_stock_after')}")
    lg = p.get('login', {})
    check('W2 登录', lg.get('failed', 1) == 0, f"QPS={lg.get('qps')} err={lg.get('failed')}")
    cw = p.get('community', {})
    check('W3 社区写', cw.get('failed', 1) == 0, f"QPS={cw.get('qps')} err={cw.get('failed')}")
    ai = report.get('ai', {})
    if ai.get('skipped'):
        check('A1 AI 任务', True, '跳过（--skip-ai，上游账号欠费）')
    else:
        check('A1 AI 任务', ai.get('completed') == ai.get('requests') and ai.get('requests', 0) > 0,
              f"{ai.get('completed')}/{ai.get('requests')} P50={ai.get('p50_ms')}ms")
    rag = report.get('rag', {})
    if rag.get('skipped'):
        check('G1 RAG 解析', True, '跳过（--skip-rag）')
    else:
        check('G1 RAG 解析', rag.get('ready') is True, f"耗时={rag.get('parse_ms')}ms")
    return verdict


def render_markdown(report):
    lines = []
    meta = report['meta']
    lines.append(f"# AgentHub 评测报告（{meta['label']}）")
    lines.append('')
    lines.append(f"- 时间：{meta['started_at']}")
    lines.append(f"- 端点：{meta['base_url']}")
    lines.append(f"- 指标版本：{meta['metrics_version']}")
    lines.append('')
    lines.append('## 功能')
    ft = report['functional'].get('tests', {})
    e2e = report['functional'].get('e2e', {})
    lines.append('')
    lines.append('| 指标 | 结果 |')
    lines.append('|---|---|')
    lines.append(f"| 自动化测试 | {ft.get('passed')}/{ft.get('total')} 通过（耗时 {ft.get('duration_s')}s） |")
    lines.append(f"| 端到端冒烟 | {'通过' if e2e.get('ok') else '失败'}（{len(e2e.get('steps', []))} 个步骤） |")
    lines.append('')
    lines.append('## 性能')
    lines.append('')
    lines.append('| 场景 | 请求 | 成功 | QPS | P50(ms) | P95(ms) | P99(ms) | 错误 |')
    lines.append('|---|---|---|---|---|---|---|---|')
    for key in ('agent_list', 'agent_detail', 'login', 'community'):
        m = report['performance'].get(key, {})
        lines.append(f"| {m.get('name')} | {m.get('requests')} | {m.get('success')} | {m.get('qps')} | "
                     f"{m.get('p50_ms')} | {m.get('p95_ms')} | {m.get('p99_ms')} | {m.get('failed')} |")
    s = report['performance'].get('seckill', {})
    lines.append(f"| seckill | {s.get('requests')} | {s.get('success_orders')} | {s.get('qps')} | "
                 f"{s.get('p50_ms')} | {s.get('p95_ms')} | {s.get('p99_ms')} | "
                 f"{s.get('other_errors')}（库存不足 {s.get('stock_shortage')}） |")
    lines.append('')
    lines.append('## AI / RAG / 资源')
    lines.append('')
    ai = report.get('ai', {})
    rag = report.get('rag', {})
    lines.append('| 指标 | 结果 |')
    lines.append('|---|---|')
    lines.append(f"| AI 任务完成 | {ai.get('completed')}/{ai.get('requests')}，P50 {ai.get('p50_ms')}ms，P95 {ai.get('p95_ms')}ms |")
    lines.append(f"| RAG 解析 | {'成功' if rag.get('ready') else '失败'}，{rag.get('parse_ms')}ms |")
    lines.append(f"| RAG 检索 | P50 {rag.get('search_p50_ms')}ms，P95 {rag.get('search_p95_ms')}ms |")
    res = report.get('resources', {})
    lines.append(f"| 后端内存 | {res.get('rss_mb')} MB，线程 {res.get('threads')} |")
    lines.append('')
    lines.append('## 判定')
    lines.append('')
    lines.append('| 检查项 | 结果 | 详情 |')
    lines.append('|---|---|---|')
    for name, v in report['verdict'].items():
        lines.append(f"| {name} | {'PASS' if v['ok'] else 'FAIL'} | {v['detail']} |")
    lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', default='baseline')
    parser.add_argument('--skip-tests', action='store_true')
    parser.add_argument('--skip-ai', action='store_true')
    parser.add_argument('--skip-rag', action='store_true')
    args = parser.parse_args()

    ensure_dir(REPORT_DIR)
    ensure_dir(TMP_DIR)
    started = now_iso()
    report = {
        'meta': {
            'label': args.label,
            'started_at': started,
            'base_url': BASE,
            'metrics_version': 'v1',
            'java': subprocess.run([JAVA_BIN, '-version'], capture_output=True, text=True).stderr.splitlines()[0]
            if os.path.exists(JAVA_BIN) else 'unknown',
        },
        'functional': {},
        'performance': {},
        'ai': {},
        'rag': {},
        'resources': {},
    }

    print('[1/8] 自动化测试...', flush=True)
    if args.skip_tests:
        report['functional']['tests'] = {'skipped': True, 'passed': 0, 'total': 0, 'failed': 0}
    else:
        report['functional']['tests'] = functional_tests()

    print('[2/8] 端到端冒烟...', flush=True)
    report['functional']['e2e'] = e2e_smoke(skip_ai=args.skip_ai)

    print('[3/8] 准备用户...', flush=True)
    tokens = prepare_tokens(30)

    print('[4/8] 读性能压测（Agent 列表 / 详情）...', flush=True)
    report['performance']['agent_list'] = bench_agent_list(tokens)
    report['performance']['agent_detail'] = bench_agent_detail(tokens)

    print('[5/8] 登录压测...', flush=True)
    report['performance']['login'] = bench_login()

    print('[6/8] 秒杀压测（库存 %d）...' % SECKILL_STOCK, flush=True)
    mysql_scalar(
        f"UPDATE agenthub.tb_seckill_package SET stock={SECKILL_STOCK}, user_limit=1, "
        f"begin_time=DATE_SUB(NOW(), INTERVAL 1 HOUR), end_time=DATE_ADD(NOW(), INTERVAL 1 HOUR) "
        f"WHERE package_id={SECKILL_PACKAGE_ID}")
    redis_cmd('DEL', 'seckill:stock:2')
    redis_cmd('DEL', 'seckill:user:2')
    seckill_tokens = prepare_tokens(SECKILL_REQUESTS)
    report['performance']['seckill'] = bench_seckill(seckill_tokens)
    # 关闭本次评测产生的未支付订单，恢复演示数据
    mysql_scalar(
        "UPDATE agenthub.tb_package_order SET status=3 "
        "WHERE package_id=2 AND status=1 AND create_time > DATE_SUB(NOW(), INTERVAL 10 MINUTE)")
    mysql_scalar(
        f"UPDATE agenthub.tb_seckill_package SET stock=500, "
        f"begin_time=DATE_SUB(NOW(), INTERVAL 1 HOUR), end_time=DATE_ADD(NOW(), INTERVAL 1 HOUR) "
        f"WHERE package_id={SECKILL_PACKAGE_ID}")
    redis_cmd('DEL', 'seckill:stock:2')
    redis_cmd('DEL', 'seckill:user:2')

    print('[7/8] 社区写压测...', flush=True)
    report['performance']['community'] = bench_community(tokens)

    print('[8/8] AI 任务 / RAG / 资源...', flush=True)
    if args.skip_ai:
        report['ai'] = {'skipped': True}
    else:
        report['ai'] = bench_ai()
    if args.skip_rag:
        report['rag'] = {'skipped': True}
    else:
        try:
            report['rag'] = bench_rag()
        except Exception as e:
            report['rag'] = {'ok': False, 'error': str(e)[:300]}
    report['resources'] = resource_metrics()
    report['verdict'] = build_verdict(report)
    report['meta']['finished_at'] = now_iso()

    ts = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    json_path = os.path.join(REPORT_DIR, f'{args.label}-{ts}.json')
    md_path = os.path.join(REPORT_DIR, f'{args.label}-{ts}.md')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(render_markdown(report))

    print('\n' + '=' * 60)
    for name, v in report['verdict'].items():
        print(f"{'PASS' if v['ok'] else 'FAIL'}  {name}  {v['detail']}")
    print('=' * 60)
    print('JSON 报告:', json_path)
    print('MD  报告:', md_path)
    failed = [k for k, v in report['verdict'].items() if not v['ok']]
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(main())
