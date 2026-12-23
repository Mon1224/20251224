package com.agenthub.commerce.service.impl;

import com.agenthub.commerce.entity.Package;
import com.agenthub.commerce.entity.SeckillPackage;
import com.agenthub.commerce.mapper.PackageMapper;
import com.agenthub.commerce.mapper.SeckillPackageMapper;
import com.agenthub.commerce.service.PackageService;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.result.Result;
import jakarta.annotation.Resource;
import org.springframework.stereotype.Service;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Collectors;

/**
 * 套餐实现：在售列表沿用原项目 VoucherMapper.xml 联表查询；活动列表补充进行状态
 */
@Service
public class PackageServiceImpl implements PackageService {

    @Resource
    private PackageMapper packageMapper;
    @Resource
    private SeckillPackageMapper seckillPackageMapper;

    @Override
    public Result list() {
        return Result.ok(packageMapper.queryPackageList());
    }

    @Override
    public Result seckillActivities() {
        List<SeckillPackage> activities = seckillPackageMapper.selectList(null);
        if (activities.isEmpty()) {
            return Result.ok(new ArrayList<>());
        }
        List<Long> packageIds = activities.stream().map(SeckillPackage::getPackageId).toList();
        Map<Long, Package> packageMap = packageMapper.selectBatchIds(packageIds).stream()
                .collect(Collectors.toMap(Package::getId, Function.identity()));

        LocalDateTime now = LocalDateTime.now();
        List<Map<String, Object>> result = new ArrayList<>();
        for (SeckillPackage activity : activities) {
            Package pkg = packageMap.get(activity.getPackageId());
            if (pkg == null
                    || pkg.getType() == null
                    || pkg.getType() != SystemConstants.PACKAGE_TYPE_SECKILL
                    || pkg.getStatus() != SystemConstants.PACKAGE_STATUS_ON) {
                continue;
            }
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("packageId", pkg.getId());
            item.put("title", pkg.getTitle());
            item.put("payValue", pkg.getPayValue());
            item.put("actualValue", pkg.getActualValue());
            item.put("stock", activity.getStock());
            item.put("userLimit", activity.getUserLimit());
            item.put("beginTime", activity.getBeginTime());
            item.put("endTime", activity.getEndTime());
            item.put("activityStatus", now.isBefore(activity.getBeginTime()) ? "NOT_STARTED"
                    : now.isAfter(activity.getEndTime()) ? "ENDED" : "RUNNING");
            result.add(item);
        }
        return Result.ok(result);
    }
}
