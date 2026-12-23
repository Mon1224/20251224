# -*- coding: utf-8 -*-
"""V2 管理后台/计费/可靠性 HTTP 冒烟。"""
import json, os, random, socket, time, urllib.error, urllib.parse, urllib.request

BASE = 'http://127.0.0.1:8081'


def redis():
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

    def cmd(*args):
        out = b'*' + str(len(args)).encode() + b'\r\n'
        for a in args:
            b = a.encode() if isinstance(a, str) else a
            out += b'$' + str(len(b)).encode() + b'\r\n' + b + b'\r\n'
        s.sendall(out)
        return reply()
    cmd('AUTH', os.environ.get('REDIS_PASSWORD', ''))
    return lambda *args: cmd(*args)


def http(method, path, payload=None, token=None, expect=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if token:
        req.add_header('authorization', token)
    if payload is not None:
        req.add_header('Content-Type', 'application/json')
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode() or '{}')
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            body = json.loads(body)
        except Exception:
            pass
        return e.code, body


def login(phone):
    redis_cmd = redis()
    http('POST', f'/user/code?phone={phone}')
    code = redis_cmd('GET', f'login:code:{phone}')
    st, d = http('POST', '/user/login', {'phone': phone, 'code': code})
    assert d.get('success'), d
    return d['data']


admin = login('13800000000')
user = login('137' + ''.join(str(random.randint(0, 9)) for _ in range(8)))

st, dash = http('GET', '/admin/dashboard', token=admin)
print('1) dashboard:', st, 'sales=', dash['data']['sales'], 'channel=', dash['data']['channel'])
st, pricing = http('GET', '/admin/pricing', token=admin)
print('2) pricing models:', list(pricing['data']['models'].keys()))

name = '冒烟Agent-' + str(int(time.time()))
st, created = http('POST', '/admin/agent', {'name': name, 'typeId': 1, 'images': '',
                                            'introduce': '冒烟', 'systemPrompt': 'test',
                                            'model': 'deepseek-v4.1-flash', 'temperature': 0.5,
                                            'tools': '', 'isSystem': 0}, token=admin)
agent_id = created['data']
st, market = http('GET', '/agent/of/name?name=' + urllib.parse.quote(name), token=user)
print('3) agent created:', agent_id, '| market hits:', len(market['data']['records']))
st, _ = http('PUT', f'/admin/agent/{agent_id}/status/0', token=admin)
st, market2 = http('GET', '/agent/of/name?name=' + urllib.parse.quote(name), token=user)
st, detail = http('GET', f'/agent/{agent_id}', token=user)
print('4) off-shelf: market hits =', len(market2['data']['records']), '| detail =', detail.get('error'))
http('PUT', f'/admin/agent/{agent_id}/status/1', token=admin)

st, pkg = http('POST', '/admin/package', {'title': '冒烟套餐-' + name, 'subTitle': 's',
                                          'rules': 'r', 'payValue': 100, 'actualValue': 1000}, token=admin)
print('5) package created:', pkg['data'])
begin = time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(time.time() - 3600))
end = time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(time.time() + 3600))
st, sk = http('POST', '/admin/package/seckill', {'title': '冒烟秒杀-' + name, 'payValue': 10,
                                                 'actualValue': 100, 'stock': 3, 'userLimit': 1,
                                                 'beginTime': begin, 'endTime': end}, token=admin)
print('6) seckill package created:', sk['data'])

st, users = http('GET', '/admin/users?current=1&keyword=137', token=admin)
print('7) users total:', users['data']['total'])
st, me = http('GET', '/user/me', token=user)
uid = me['data']['id']
http('PUT', f'/admin/user/{uid}/status/0', token=admin)
st, blocked = http('GET', '/user/me', token=user)
print('8) disabled user /user/me status:', st)
http('PUT', f'/admin/user/{uid}/status/1', token=admin)
http('PUT', f'/admin/user/{uid}/quota', {'delta': 1234, 'reason': '冒烟发放'}, token=admin)
st, wallet = http('GET', '/user/wallet', token=user)
print('9) quota adjusted, credits =', wallet['data']['credits'])

st, orders = http('GET', '/admin/orders', token=admin)
print('10) orders total:', orders['data']['total'])
st, ch = http('GET', '/admin/ops/channel', token=admin)
print('11) channel:', ch['data'])
st, op = http('POST', '/admin/ops/close-expired', token=admin)
print('12) close-expired:', op['data'])
st, op2 = http('POST', '/admin/ops/reconcile-stock', token=admin)
print('13) reconcile-stock:', op2['data'])
st, stats = http('GET', '/ai/usage/stats?days=7', token=user)
print('14) usage stats:', stats['data']['totalTasks'], 'tasks,', stats['data']['totalCredits'], 'credits')
