`docs/01_npu_driver_移植.md`
> **作用**：记录内核层的修改。包括驱动文件的合并、内核 Kconfig/Makefile 的增改，特别是解决 Glibc 内核接口不一致（OPP Table 缺失）和设备树节点内存冲突的深水区调试经验。

---

# 第一部分：RKNPU 内核驱动移植与设备树配置

由于 OpenHarmony 5.0 标准系统的标准 Linux 5.10 内核默认并未启用或集成 Rockchip NPU（RKNPU）的硬件驱动，本节将指导如何将 RKNPU 内核驱动移植至系统内核树中，并完成硬件设备树节点的适配。

---

## 1. 驱动源码合并与构建系统适配

从 Rockchip Linux SDK 5.10 内核中提取对应的 RKNPU 核心驱动及相关依赖，并复制至 OpenHarmony 内核源码树中：

```bash
# 1. 复制 NPU 核心驱动
cp -r rockchip_src/kernel/drivers/rknpu/ ohos5/kernel/linux/linux-5.10/drivers/

# 2. 复制依赖的 OPP (Operating Performance Points) 与 IOMMU 核心组件
cp rockchip_src/kernel/drivers/iommu/rockchip-iommu.c ohos5/kernel/linux/linux-5.10/drivers/iommu/
cp rockchip_src/kernel/drivers/soc/rockchip/rockchip_opp_select.c ohos5/kernel/linux/linux-5.10/drivers/soc/rockchip/
cp rockchip_src/kernel/include/soc/rockchip/* ohos5/kernel/linux/linux-5.10/include/soc/rockchip/
```

### 修改内核编译选项文件
1. 修改 `drivers/Makefile`，在末尾添加：
   ```makefile
   obj-$(CONFIG_ROCKCHIP_RKNPU)    += rknpu/
   ```
2. 修改 `drivers/Kconfig`，在末尾添加：
   ```kconfig
   source "drivers/rknpu/Kconfig"
   ```

---

## 2. 5.10 内核接口的兼容性修复

由于 OpenHarmony 原生内核移除了部分 Rockchip 私有函数，需要手动修改以下文件以保证编译顺利通过：

### 2.1 补充电源管理 OPP 卸载函数
* **修改路径**：`kernel/linux/linux-5.10/include/soc/rockchip/rockchip_opp_select.h`
在 `rockchip_init_opp_table` 声明后补充：
```c
void rockchip_uninit_opp_table(struct device *dev, struct rockchip_opp_info *info);
```
在文件末尾补充桩函数：
```c
static inline void rockchip_uninit_opp_table(struct device *dev, struct rockchip_opp_info *info) {}
```

* **修改路径**：`kernel/linux/linux-5.10/drivers/soc/rockchip/rockchip_opp_select.c`
在文件末尾实现该函数：
```c
void rockchip_uninit_opp_table(struct device *dev, struct rockchip_opp_info *info)
{
    struct opp_table *opp_table;
    if (info) {
        kfree(info->opp_table);
        info->opp_table = NULL;
        devm_kfree(dev, info->clks);
        info->clks = NULL;
        devm_kfree(dev, info->volt_rm_tbl);
        info->volt_rm_tbl = NULL;
    }
    opp_table = dev_pm_opp_get_opp_table(dev);
    if (IS_ERR(opp_table)) return;
    dev_pm_opp_of_remove_table(dev);
    if (opp_table->prop_name) dev_pm_opp_put_prop_name(opp_table);
    if (opp_table->supported_hw) dev_pm_opp_put_supported_hw(opp_table);
    dev_pm_opp_put_opp_table(opp_table);
}
EXPORT_SYMBOL(rockchip_uninit_opp_table);
```

### 2.2 替换 vm_flags 操作宏 (适配 5.10 GEM)
在 `kernel/drivers/rknpu/rknpu_gem.c` 中，将不兼容的高版本 `vm_flags_clear` 和 `vm_flags_set` 宏操作替换为直接的位操作以适配 5.10 内核：
```c
// 将 vm_flags_clear(vma, VM_PFNMAP); 替换为：
vma->vm_flags &= ~VM_PFNMAP;

// 将 vm_flags_set(vma, VM_MIXEDMAP); 替换为：
vma->vm_flags |= VM_MIXEDMAP;
```

---

## 3. 设备树（DTS）资源分配与冲突解决

1. **开启 NPU 与电源域**：在 `kernel/linux/linux-5.10/arch/arm64/boot/dts/rockchip/rk3568.dtsi` 中，取消 `pd_npu` 的注释，将 `rknpu` 节点的 `status` 变更为 `"okay"`。
2. **解决物理寄存器基地址冲突**：
   * **现象**：内核在初始化阶段报错 `NPU device init failed`。
   * **根因**：原有设备树分配给 NPU 的基地址 `0xfed40000` 与板卡其他硬件预留的 I/O 内存发生了冲突。
   * **解决**：检查 `/proc/iomem` 并修改基地址。将寄存器基地址重新配置为未被占用的安全区间：`0xfed50000`。

---

## 4. 内核编译配置与板端验证

### 4.1 配置文件修改
在 `kernel/linux/config/linux-5.10/rk3568/arch/arm64_defconfig` 中强制开启以下属性：
```kconfig
CONFIG_DRM=y
CONFIG_DRM_ROCKCHIP=y
CONFIG_ROCKCHIP_IOMMU=y
CONFIG_DMABUF_HEAPS=y
CONFIG_ROCKCHIP_RKNPU=y
CONFIG_ROCKCHIP_RKNPU_DEBUG_FS=y
CONFIG_ROCKCHIP_RKNPU_DRM_GEM=y
```

### 4.2 板端加载验证
烧录后，在开发板的 shell 中执行以下命令检验驱动是否成功挂载：
```bash
# 检查 DRM 节点关联
ls -la /sys/class/drm/ | grep npu
# 输出应包含 card1 链接到 *.npu 的记录

# 检查 RKNPU 驱动版本
cat /sys/kernel/debug/rknpu/version
# 应输出：RKNPU driver: v0.9.8
```