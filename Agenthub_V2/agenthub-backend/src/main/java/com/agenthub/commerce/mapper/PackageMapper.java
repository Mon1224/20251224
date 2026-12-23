package com.agenthub.commerce.mapper;

import com.agenthub.commerce.entity.Package;
import com.agenthub.commerce.vo.PackageVO;
import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import org.apache.ibatis.annotations.Mapper;

import java.util.List;

@Mapper
public interface PackageMapper extends BaseMapper<Package> {

    /** 在售套餐列表（LEFT JOIN 秒杀活动，沿用原项目 VoucherMapper.xml 联表方式） */
    List<PackageVO> queryPackageList();
}
