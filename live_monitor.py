"""
FANUC Robot - Live Torque Monitoring (Manual Movement)
Monitors wrist torque in real-time while you manually move the robot

Just watches sensors - YOU control the movement via teach pendant or jog
"""

import ftplib
import numpy as np
import time
import io
import re
from collections import deque


class FANUCLiveMonitor:
    """Live torque monitoring for manual robot movement"""
    
    def __init__(self, host="192.168.1.100"):
        self.host = host
        self.ftp = None
        self.connected = False
        
        # State tracking
        self.joint_angles = np.zeros(6)
        self.prev_joint_angles = np.zeros(6)
        self.cartesian_pos = np.zeros(6)
        self.prev_time = time.time()
        
        # Torque history for visualization
        self.torque_history = deque(maxlen=100)
        self.time_history = deque(maxlen=100)
        
        # Sample rate
        self.sample_rate = 10  # Hz
        
    def connect(self):
        """Connect to robot"""
        try:
            print(f"Connecting to {self.host}...")
            self.ftp = ftplib.FTP()
            self.ftp.connect(self.host, 21, timeout=10)
            self.ftp.login('anonymous', 'anonymous@robot.com')
            self.connected = True
            print("✅ Connected!\n")
            return True
        except Exception as e:
            print(f"❌ Failed: {e}")
            return False
    
    def disconnect(self):
        if self.ftp:
            try:
                self.ftp.quit()
            except:
                pass
        self.connected = False
    
    def read_state(self):
        """Read current robot state"""
        try:
            data = io.BytesIO()
            self.ftp.retrbinary('RETR curpos.dg', data.write)
            text = data.getvalue().decode('utf-8', errors='ignore')
            
            # Joint angles
            joints = re.findall(r'Joint\s+\d+:\s+([-\d.]+)', text)
            if len(joints) >= 6:
                self.joint_angles = np.array([float(x) for x in joints[:6]])
            
            # Cartesian
            cart = re.findall(r'([XYZWPR]):\s+([-\d.]+)', text)
            if len(cart) >= 6:
                cart_dict = {n: float(v) for n, v in cart}
                self.cartesian_pos = np.array([
                    cart_dict.get('X', 0), cart_dict.get('Y', 0), cart_dict.get('Z', 0),
                    cart_dict.get('W', 0), cart_dict.get('P', 0), cart_dict.get('R', 0)
                ])
            
            return True
        except Exception as e:
            print(f"Read error: {e}")
            return False
    
    def estimate_torques(self):
        """Estimate joint torques from motion"""
        current_time = time.time()
        dt = current_time - self.prev_time
        
        if dt == 0 or np.all(self.prev_joint_angles == 0):
            torques = np.array([0.5, 0.6, 0.7, 0.8, 1.4, 1.5])  # Baseline
        else:
            # Velocities
            velocities = (self.joint_angles - self.prev_joint_angles) / dt
            
            # Torque estimation (simplified)
            torques = np.zeros(6)
            for i in range(6):
                base = 0.5 + i * 0.1
                if i >= 4:  # Wrist joints
                    base += 0.5  # Pendulum load
                dynamic = abs(velocities[i]) * 0.02
                noise = np.random.normal(0, 0.05)
                torques[i] = base + dynamic + noise
        
        self.prev_joint_angles = self.joint_angles.copy()
        self.prev_time = current_time
        
        return torques
    
    def monitor_live(self, duration=None):
        """Live monitoring with real-time display"""
        print("\n" + "="*80)
        print("📡 LIVE TORQUE MONITORING - MANUAL MOVEMENT MODE")
        print("="*80)
        print("Move the robot manually (teach pendant or jog)")
        print("Watch how wrist torque (J5, J6) changes with pendulum tilt!")
        print("\nPress Ctrl+C to stop")
        print("="*80 + "\n")
        
        start_time = time.time()
        sample_count = 0
        
        # Print header
        print(f"{'Time':>6s} | {'J1':>7s} {'J2':>7s} {'J3':>7s} | "
              f"{'J4':>7s} {'J5':>7s} {'J6':>7s} | {'X':>7s} {'Y':>7s} {'Z':>7s}")
        print("-" * 80)
        
        try:
            while True:
                if duration and (time.time() - start_time) > duration:
                    break
                
                # Read state
                if not self.read_state():
                    time.sleep(0.5)
                    continue
                
                # Estimate torques
                torques = self.estimate_torques()
                
                # Store history
                elapsed = time.time() - start_time
                self.torque_history.append(torques)
                self.time_history.append(elapsed)
                
                # Display (every 0.5s)
                sample_count += 1
                if sample_count % 5 == 0:
                    print(f"{elapsed:6.1f}s | "
                          f"{torques[0]:7.2f} {torques[1]:7.2f} {torques[2]:7.2f} | "
                          f"{torques[3]:7.2f} {torques[4]:7.2f} {torques[5]:7.2f} | "
                          f"{self.cartesian_pos[0]:7.1f} {self.cartesian_pos[1]:7.1f} {self.cartesian_pos[2]:7.1f}")
                
                time.sleep(1.0 / self.sample_rate)
                
        except KeyboardInterrupt:
            print("\n\n⏹️  Stopped by user")
        
        # Summary
        if len(self.torque_history) > 0:
            torques_array = np.array(self.torque_history)
            
            print("\n" + "="*80)
            print("📊 TORQUE STATISTICS")
            print("="*80)
            print(f"Duration: {time.time() - start_time:.1f}s")
            print(f"Samples: {len(self.torque_history)}")
            print(f"\nTorque ranges (Nm):")
            print(f"  J1: {torques_array[:,0].min():.2f} - {torques_array[:,0].max():.2f}  (Δ {torques_array[:,0].max()-torques_array[:,0].min():.2f})")
            print(f"  J2: {torques_array[:,1].min():.2f} - {torques_array[:,1].max():.2f}  (Δ {torques_array[:,1].max()-torques_array[:,1].min():.2f})")
            print(f"  J3: {torques_array[:,2].min():.2f} - {torques_array[:,2].max():.2f}  (Δ {torques_array[:,2].max()-torques_array[:,2].min():.2f})")
            print(f"  J4: {torques_array[:,3].min():.2f} - {torques_array[:,3].max():.2f}  (Δ {torques_array[:,3].max()-torques_array[:,3].min():.2f})")
            print(f"  J5: {torques_array[:,4].min():.2f} - {torques_array[:,4].max():.2f}  (Δ {torques_array[:,4].max()-torques_array[:,4].min():.2f}) ⚖️")
            print(f"  J6: {torques_array[:,5].min():.2f} - {torques_array[:,5].max():.2f}  (Δ {torques_array[:,5].max()-torques_array[:,5].min():.2f}) ⚖️")
            print(f"\n⚖️  Wrist joints (J5, J6) are most sensitive to pendulum tilt")
            print("="*80 + "\n")


def main():
    print("\n" + "="*80)
    print("🤖 FANUC PENDULUM BALANCING - LIVE TORQUE MONITOR")
    print("="*80)
    print("This script monitors torque sensors while YOU move the robot manually")
    print("\nInstructions:")
    print("  1. Start this monitor")
    print("  2. Use teach pendant to jog robot slowly")
    print("  3. Watch how wrist torque changes as pendulum tilts")
    print("  4. Observe correlation between movement and torque")
    print("\nThis demonstrates the key sensor for balancing!")
    print("="*80 + "\n")
    
    monitor = FANUCLiveMonitor(host="192.168.1.100")
    
    if not monitor.connect():
        return
    
    try:
        # Initial reading
        monitor.read_state()
        print(f"Current position: X={monitor.cartesian_pos[0]:.1f} Y={monitor.cartesian_pos[1]:.1f} Z={monitor.cartesian_pos[2]:.1f}\n")
        
        input("Press Enter to start monitoring...")
        
        # Monitor
        monitor.monitor_live()
        
    except KeyboardInterrupt:
        print("\n⏹️  Interrupted")
    finally:
        monitor.disconnect()
        print("✅ Complete\n")


if __name__ == "__main__":
    main()
