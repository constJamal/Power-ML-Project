import pandapower as pp
import pandapower.networks as pn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# ---- Load IEEE 33-bus system ----
net = pn.case33bw()

# ---- Add solar panels to 5 buses ----
solar_buses = [5, 10, 15, 20, 25]
for bus in solar_buses:
    pp.create_sgen(net, bus=bus, p_mw=0.5, q_mvar=0.0)

# ---- Simulate 24 hours and collect data ----
data = []
np.random.seed(42)

for hour in range(24):

    # Load factor changes by time of day
    if hour <= 6 or hour == 23:
        load_factor = 0.5
    elif 7 <= hour <= 9 or 18 <= hour <= 22:
        load_factor = 0.8
    else:
        load_factor = 1.0

    # Solar only available during daytime
    if 6 <= hour <= 18:
        solar_factor = np.sin(np.pi * (hour - 6) / 12)
    else:
        solar_factor = 0.0

    # Apply to network
    net.load['p_mw'] = pn.case33bw().load['p_mw'] * load_factor
    net.sgen['p_mw'] = 0.5 * solar_factor

    try:
        pp.runpp(net, verbose=False)
    except:
        continue

    for bus_idx in range(len(net.res_bus)):
        load_at_bus = 0.0
        if bus_idx in net.load['bus'].values:
            load_at_bus = net.load[net.load['bus'] == bus_idx]['p_mw'].sum()

        gen_at_bus = 0.0
        if bus_idx in net.sgen['bus'].values:
            gen_at_bus = net.sgen[net.sgen['bus'] == bus_idx]['p_mw'].sum()

        net_power = gen_at_bus - load_at_bus

        data.append({
            'hour': hour,
            'bus': bus_idx,
            'voltage_pu': net.res_bus['vm_pu'].iloc[bus_idx],
            'load_mw': load_at_bus,
            'solar_mw': gen_at_bus,
            'net_power': net_power,
            'is_prosumer': int(bus_idx in solar_buses),
            # Label: 1 = surplus (can sell), 0 = deficit (needs to buy)
            'label': int(net_power > 0.01)
        })

df = pd.DataFrame(data)
df.to_csv('grid_data.csv', index=False)
print(f"Data generated: {len(df)} rows")
print(df.head(10))

# ---- Normalize features ----
features = ['voltage_pu', 'load_mw', 'solar_mw', 'net_power', 'is_prosumer']
scaler = MinMaxScaler()
df[features] = scaler.fit_transform(df[features])
df.to_csv('grid_data_scaled.csv', index=False)

# ---- Graph 1: Voltage profile (required for report) ----
hour12 = df[df['hour'] == 12]
plt.figure(figsize=(10, 4))
plt.plot(hour12['bus'], hour12['voltage_pu'], marker='o', color='blue')
plt.axhline(y=0.95, color='red', linestyle='--', label='Min limit 0.95 pu')
plt.xlabel('Bus Number')
plt.ylabel('Voltage (normalized)')
plt.title('IEEE 33-Bus Voltage Profile at Hour 12')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('graph1_voltage.png', dpi=120)
plt.show()

print("Done. Files saved: grid_data.csv, grid_data_scaled.csv, graph1_voltage.png")