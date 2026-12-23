-- 秒杀预扣脚本（迁移自原黑马点评项目 seckill.lua，扩展为支持每人限购数量）
-- KEYS[1] 活动库存 key: seckill:stock:{packageId}
-- KEYS[2] 用户限购计数 key: seckill:user:{packageId}（Hash，field 为用户 id）
-- ARGV[1] 用户 id
-- ARGV[2] 每人限购数量
-- 返回：0 预扣成功；1 库存不足；2 达到限购

local stock = redis.call('get', KEYS[1])
if stock == nil or tonumber(stock) <= 0 then
    return 1
end

local bought = tonumber(redis.call('hget', KEYS[2], ARGV[1]) or '0')
if bought >= tonumber(ARGV[2]) then
    return 2
end

redis.call('hincrby', KEYS[2], ARGV[1], 1)
redis.call('incrby', KEYS[1], -1)
return 0
