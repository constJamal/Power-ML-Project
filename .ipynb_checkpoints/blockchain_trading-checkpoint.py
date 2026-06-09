import hashlib
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Block — one unit of the chain
# ============================================================
class Block:
    def __init__(self, index, transactions, previous_hash):
        self.index         = index
        self.timestamp     = time.time()
        self.transactions  = transactions
        self.previous_hash = previous_hash
        self.nonce         = 0
        self.hash          = self.compute_hash()

    def compute_hash(self):
        # Convert block contents to a string, then SHA-256 hash it
        block_string = json.dumps({
            'index':        self.index,
            'timestamp':    self.timestamp,
            'previous_hash':self.previous_hash,
            'nonce':        self.nonce,
            'transactions': self.transactions
        }, sort_keys=True)
        return hashlib.sha256(block_string.encode()).hexdigest()

    def mine(self, difficulty=2):
        # Keep trying nonces until hash starts with enough zeros
        target = '0' * difficulty
        while not self.hash.startswith(target):
            self.nonce += 1
            self.hash = self.compute_hash()

# ============================================================
# Blockchain — the full ledger
# ============================================================
class Blockchain:
    def __init__(self):
        self.chain   = []
        self.pending = []
        # Genesis block
        genesis = Block(0, [], '0' * 64)
        self.chain.append(genesis)
        print("Genesis block created.")

    def add_transaction(self, seller, buyer, energy_kwh, price):
        # Simple validation rules (smart contract logic)
        if seller == buyer:
            return False
        if energy_kwh <= 0 or energy_kwh > 10:
            return False
        if price <= 0:
            return False

        self.pending.append({
            'seller':     seller,
            'buyer':      buyer,
            'energy_kwh': round(energy_kwh, 3),
            'price':      price,
            'total':      round(energy_kwh * price, 2)
        })
        return True

    def mine_block(self):
        if not self.pending:
            return None
        block = Block(
            index=len(self.chain),
            transactions=self.pending.copy(),
            previous_hash=self.chain[-1].hash
        )
        start = time.time()
        block.mine(difficulty=2)
        elapsed = round(time.time() - start, 4)
        self.chain.append(block)
        self.pending = []
        return block, elapsed

    def is_valid(self):
        # Check every block's hash and chain link
        for i in range(1, len(self.chain)):
            curr = self.chain[i]
            prev = self.chain[i - 1]
            if curr.hash != curr.compute_hash():
                return False
            if curr.previous_hash != prev.hash:
                return False
        return True

# ============================================================
# Run the trading simulation
# ============================================================
df = pd.read_csv('trading_data.csv')
bc = Blockchain()

perf_log = []
total_energy = 0.0
total_revenue = 0.0

for hour in range(24):
    hour_df = df[df['hour'] == hour]
    surplus = hour_df[hour_df['predicted'] == 1]['bus'].tolist()
    deficit = hour_df[hour_df['predicted'] == 0]['bus'].tolist()

    if not surplus or not deficit:
        continue

    # Simple dynamic price based on supply vs demand
    ratio = len(surplus) / max(len(deficit), 1)
    if ratio > 1.5:
        price = 4.0    # lots of supply, cheaper
    elif ratio > 1.0:
        price = 5.0    # balanced
    else:
        price = 6.5    # high demand, more expensive

    # Match pairs: each surplus bus trades with one deficit bus
    pairs = min(len(surplus), len(deficit))
    for i in range(pairs):
        energy = round(np.random.uniform(0.5, 2.0), 3)
        bc.add_transaction(
            seller=surplus[i],
            buyer=deficit[i],
            energy_kwh=energy,
            price=price
        )

    # Mine all pending transactions into one block
    result = bc.mine_block()
    if result:
        block, elapsed = result
        n = len(block.transactions)
        e = sum(t['energy_kwh'] for t in block.transactions)
        r = sum(t['total'] for t in block.transactions)
        total_energy   += e
        total_revenue  += r
        perf_log.append({
            'hour':    hour,
            'block':   block.index,
            'trades':  n,
            'energy':  round(e, 3),
            'revenue': round(r, 2),
            'time_s':  elapsed
        })
        print(f"Hour {hour:02d} | Block #{block.index} | "
              f"{n} trades | {e:.2f} kWh | {r:.2f} PKR | mined in {elapsed}s")

# ---- Final summary (screenshot this) ----
print("\n===== BLOCKCHAIN TRADING SUMMARY =====")
print(f"Total blocks mined   : {len(bc.chain) - 1}")
print(f"Total trades         : {sum(p['trades'] for p in perf_log)}")
print(f"Total energy traded  : {total_energy:.2f} kWh")
print(f"Total revenue        : {total_revenue:.2f} PKR")
print(f"Blockchain valid     : {bc.is_valid()}")

# ---- Tamper detection demo ----
print("\n--- Tamper Detection Test ---")
print(f"Chain valid before tampering: {bc.is_valid()}")
if len(bc.chain) > 1 and bc.chain[1].transactions:
    bc.chain[1].transactions[0]['energy_kwh'] = 9999
    print(f"Chain valid after tampering : {bc.is_valid()}")

# ---- Graph 4: Trades and energy per hour ----
if perf_log:
    perf_df = pd.DataFrame(perf_log)

    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax2 = ax1.twinx()
    ax1.bar(perf_df['hour'], perf_df['trades'], color='steelblue', alpha=0.7, label='Trades')
    ax2.plot(perf_df['hour'], perf_df['energy'], color='orange', marker='o', label='Energy (kWh)')
    ax1.set_xlabel('Hour')
    ax1.set_ylabel('Number of Trades', color='steelblue')
    ax2.set_ylabel('Energy Traded (kWh)', color='orange')
    plt.title('P2P Energy Trades and Volume per Hour')
    fig.tight_layout()
    plt.savefig('graph4_trading.png', dpi=120)
    plt.show()

print("\nDone. Saved: graph4_trading.png")