# Data Dictionary

## 1. `products.csv`
| Column | Type | Description |
|---|---|---|
| `product_id` | str | Unique product identifier (`P1`..`P5`) |
| `product_name` | str | Descriptive product name |
| `base_unit_cost` | float | Base procurement cost per unit (\$) |
| `selling_price` | float | Unit market selling price (\$) |
| `holding_cost_per_unit` | float | Inventory holding cost per unit over horizon (\$) |
| `shortage_penalty_per_unit` | float | Penalty cost per unit of unmet demand (\$) |
| `disposal_cost_per_unit` | float | End-of-horizon excess inventory disposal cost (\$) |
| `unit_volume` | float | Warehouse storage volume consumed per unit |
| `base_daily_demand` | float | Mean daily demand baseline |

## 2. `warehouses.csv`
| Column | Type | Description |
|---|---|---|
| `warehouse_id` | str | Unique warehouse identifier (`W1`..`W3`) |
| `region` | str | Geographical region |
| `capacity_units` | int | Maximum volume capacity |
| `fixed_operating_cost` | float | Fixed facility cost (\$) |
| `handling_cost_per_unit` | float | Per-unit handling cost (\$) |

## 3. `suppliers.csv`
| Column | Type | Description |
|---|---|---|
| `supplier_id` | str | Unique supplier identifier (`S1`..`S4`) |
| `supplier_name` | str | Supplier name |
| `fixed_contract_cost` | float | Fixed activation cost if selected (\$) |
| `cost_multiplier` | float | Relative unit cost multiplier |
| `reliability_prob` | float | Probability of full capacity availability in $(0, 1]$ |
| `lead_time_days` | int | Nominal delivery lead time (days) |
| `min_order_qty` | int | Minimum order quantity if selected |
| `max_capacity_units` | int | Maximum supply capacity (units) |

## 4. `demand_history.csv`
| Column | Type | Description |
|---|---|---|
| `date` | date | Observation date (`YYYY-MM-DD`) |
| `product_id` | str | Product identifier |
| `market_id` | str | Market identifier (`M1`..`M4`) |
| `demand` | int | Non-negative daily demand (units) |
| `promo_flag` | int | Binary promotional indicator |
| `macro_index` | float | Macroeconomic demand covariate |
| `unit_price` | float | Effective selling price (\$) |
