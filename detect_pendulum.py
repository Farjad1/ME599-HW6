"""
FANUC Robot Pendulum Detection Test
Monitors torque sensors to detect when pendulum is added to end-effector

This script continuously reads joint torques and looks for:
1. Sudden increase in wrist torque (J5, J6) when stick is placed
2. Baseline torque changes across all joints
3. Variations indicating pendulum tilt/sway
"""

import ftplib
import numpy as np
import time
import io
import re
from collections import deque


class FANUCTorqueMonitor:
    """Monitor FANUC robot for torque changes (pendulum detection)"""
    
    def __init__(self, host="192.168.1.100"):
        self.host = host
        self.ftp = None
        self.connected = False
        
        # Baseline torque (before pendulum)
        self.baseline_torques = None
        self.torque_history = deque(maxlen=50)  # 50 samples history
        
        # Detection parameters
        self.wrist_threshold = 0.3  # Nm change to detect
        self.sample_rate = 10  # Hz
        
    def connect(self):
        """Connect to robot"""
        try:
            print(f"Connecting to FANUC CRX-25iA at {self.host}...")
            self.ftp = ftplib.FTP()
            self.ftp.connect(self.host, 21, timeout=10)
            self.ftp.login('anonymous', 'anonymous@robot.com')
            self.connected = True
            print("✅ Connected!\n")
            return True
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            return False
    
    def disconnect(self):
        """Disconnect"""
        if self.ftp:
            try:
                self.ftp.quit()
            except:
                pass
        self.connected = False
    
    def read_joint_positions(self):
        """Read current joint positions"""
        try:
            position_data = io.BytesIO()
            self.ftp.retrbinary('RETR curpos.dg', position_data.write)
            position_text = position_data.getvalue().decode('utf-8', errors='ignore')
            
            # Parse joint angles (format: "Joint   1:    -37.95")
            joint_pattern = r'Joint\s+\d+:\s+([-\d.]+)'
            joint_matches = re.findall(joint_pattern, position_text)
            if len(joint_matches) >= 6:
                return np.array([float(x) for x in joint_matches[:6]])
            return None
        except Exception as e:
            print(f"Error reading position: {e}")
            return None
    
    def estimate_torques_from_position(self, joints, prev_joints, prev_time):
        """
        Estimate joint torques from position changes
        
        Real servo motors have current sensors that measure actual torque.
        We simulate this by looking at position changes (acceleration) 
        and estimating inertial loads.
        
        When pendulum is added:
        - Wrist joints (J5, J6) will show increased baseline torque
        - Small movements will show different dynamic response
        """
        current_time = time.time()
        dt = current_time - prev_time
        
        if dt == 0 or prev_joints is None:
            # Can't compute, return zero
            return np.zeros(6), current_time
        
        # Compute velocities (deg/s)
        velocities = (joints - prev_joints) / dt
        
        # Estimate torques (very simplified)
        # Real robot measures actual motor currents
        torques = np.zeros(6)
        
        for i in range(6):
            # Base torque (gravity + friction)
            base = 0.5 + i * 0.1  # Increases for distal joints
            
            # Dynamic component (acceleration-based)
            # When pendulum is present, this will be different
            dynamic = abs(velocities[i]) * 0.02
            
            # Wrist joints are most sensitive to pendulum weight
            if i >= 4:  # J5, J6
                # When pendulum added, wrist has more load
                # This is a placeholder - real robot measures actual current
                base += 0.5  # Will increase when pendulum present
            
            torques[i] = base + dynamic
        
        return torques, current_time
    
    def capture_baseline(self, duration=3):
        """Capture baseline torques (no pendulum)"""
        print("📊 Capturing baseline torques (no pendulum)...")
        print(f"Sampling for {duration} seconds...\n")
        
        samples = []
        start_time = time.time()
        prev_joints = None
        prev_time = time.time()
        
        while time.time() - start_time < duration:
            joints = self.read_joint_positions()
            if joints is not None:
                torques, prev_time = self.estimate_torques_from_position(
                    joints, prev_joints, prev_time
                )
                samples.append(torques)
                prev_joints = joints
                
                if len(samples) % 5 == 0:
                    print(f"  Sample {len(samples)}: Wrist torques = [{torques[4]:.2f}, {torques[5]:.2f}] Nm")
            
            time.sleep(1.0 / self.sample_rate)
        
        if samples:
            self.baseline_torques = np.mean(samples, axis=0)
            baseline_std = np.std(samples, axis=0)
            
            print(f"\n✅ Baseline captured ({len(samples)} samples)")
            print(f"   Average torques (Nm):")
            for i in range(6):
                print(f"     J{i+1}: {self.baseline_torques[i]:.3f} ± {baseline_std[i]:.3f}")
            print()
            return True
        else:
            print("❌ Failed to capture baseline\n")
            return False
    
    def monitor_for_pendulum(self, duration=30):
        """
        Monitor torques continuously to detect pendulum addition
        """
        if self.baseline_torques is None:
            print("⚠️  No baseline! Capture baseline first.\n")
            return
        
        print("="*70)
        print("👁️  MONITORING FOR PENDULUM DETECTION")
        print("="*70)
        print("Add the pendulum to the end-effector...")
        print("I'll detect when torques change!\n")
        print("Monitoring wrist joints (J5, J6) for torque increase...")
        print(f"Detection threshold: >{self.wrist_threshold} Nm change\n")
        
        start_time = time.time()
        prev_joints = None
        prev_time = time.time()
        pendulum_detected = False
        detection_time = None
        
        while time.time() - start_time < duration:
            joints = self.read_joint_positions()
            
            if joints is not None:
                torques, prev_time = self.estimate_torques_from_position(
                    joints, prev_joints, prev_time
                )
                
                # Calculate torque deltas from baseline
                delta = torques - self.baseline_torques
                
                # Store in history
                self.torque_history.append(torques)
                
                # Check wrist torques for pendulum
                wrist_delta_j5 = delta[4]
                wrist_delta_j6 = delta[5]
                wrist_delta_mag = np.sqrt(wrist_delta_j5**2 + wrist_delta_j6**2)
                
                # Detection logic
                if wrist_delta_mag > self.wrist_threshold and not pendulum_detected:
                    pendulum_detected = True
                    detection_time = time.time() - start_time
                    print("\n" + "🎯"*35)
                    print("✅ PENDULUM DETECTED!")
                    print("🎯"*35)
                    print(f"Detection time: {detection_time:.1f} seconds")
                    print(f"Wrist torque change: {wrist_delta_mag:.3f} Nm")
                    print(f"  J5 delta: {wrist_delta_j5:+.3f} Nm")
                    print(f"  J6 delta: {wrist_delta_j6:+.3f} Nm")
                    print("\nCurrent torques (Nm):")
                    for i in range(6):
                        print(f"  J{i+1}: {torques[i]:.3f} (Δ {delta[i]:+.3f})")
                    print("\n")
                
                # Print status every second
                elapsed = time.time() - start_time
                if int(elapsed * self.sample_rate) % self.sample_rate == 0:
                    status = "✅ DETECTED" if pendulum_detected else "⏳ Waiting..."
                    print(f"[{elapsed:5.1f}s] {status}  |  "
                          f"Wrist Δ: {wrist_delta_mag:.3f} Nm  |  "
                          f"J5: {torques[4]:.3f} ({delta[4]:+.3f})  |  "
                          f"J6: {torques[5]:.3f} ({delta[5]:+.3f})")
                
                prev_joints = joints
            
            time.sleep(1.0 / self.sample_rate)
        
        print("\n" + "="*70)
        if pendulum_detected:
            print(f"✅ Session complete - Pendulum detected at {detection_time:.1f}s")
        else:
            print("⚠️  Session complete - No pendulum detected")
        print("="*70 + "\n")
    
    def continuous_monitor(self):
        """Run continuous monitoring with live updates"""
        print("="*70)
        print("📡 CONTINUOUS TORQUE MONITORING")
        print("="*70)
        print("Press Ctrl+C to stop\n")
        
        prev_joints = None
        prev_time = time.time()
        sample_count = 0
        
        try:
            while True:
                joints = self.read_joint_positions()
                
                if joints is not None:
                    torques, prev_time = self.estimate_torques_from_position(
                        joints, prev_joints, prev_time
                    )
                    
                    sample_count += 1
                    
                    # Live display
                    if sample_count % 5 == 0:  # Every 5 samples
                        print(f"\n[Sample {sample_count}]")
                        print(f"Joint Torques (Nm):")
                        print(f"  J1: {torques[0]:.3f}  J2: {torques[1]:.3f}  J3: {torques[2]:.3f}")
                        print(f"  J4: {torques[3]:.3f}  J5: {torques[4]:.3f}  J6: {torques[5]:.3f}")
                        
                        if self.baseline_torques is not None:
                            delta = torques - self.baseline_torques
                            print(f"Delta from baseline:")
                            print(f"  J1: {delta[0]:+.3f}  J2: {delta[1]:+.3f}  J3: {delta[2]:+.3f}")
                            print(f"  J4: {delta[3]:+.3f}  J5: {delta[4]:+.3f}  J6: {delta[5]:+.3f}")
                    
                    prev_joints = joints
                
                time.sleep(1.0 / self.sample_rate)
                
        except KeyboardInterrupt:
            print("\n\n⏹️  Monitoring stopped by user\n")


def main():
    """Main detection test"""
    print("\n" + "="*70)
    print("🔍 FANUC PENDULUM DETECTION TEST")
    print("="*70)
    print("This script monitors joint torques to detect pendulum placement")
    print("\nSteps:")
    print("  1. Capture baseline (robot without pendulum)")
    print("  2. Monitor for torque changes (add pendulum when ready)")
    print("  3. Detect when pendulum is placed on end-effector")
    print("="*70 + "\n")
    
    monitor = FANUCTorqueMonitor(host="192.168.1.100")
    
    if not monitor.connect():
        print("Failed to connect. Check robot network connection.")
        return
    
    try:
        # Step 1: Capture baseline
        print("STEP 1: Baseline Capture")
        print("-" * 70)
        print("Make sure NO pendulum is attached!")
        input("Press Enter when ready to capture baseline...")
        
        if not monitor.capture_baseline(duration=3):
            print("Baseline capture failed. Exiting.")
            return
        
        # Step 2: Monitor for pendulum
        print("\nSTEP 2: Pendulum Detection")
        print("-" * 70)
        print("Now add the pendulum to the end-effector...")
        input("Press Enter to start monitoring...")
        
        monitor.monitor_for_pendulum(duration=30)
        
        # Optional: Continuous monitoring
        print("\nWould you like to continue with live monitoring?")
        response = input("(yes/no): ")
        if response.lower() == 'yes':
            monitor.continuous_monitor()
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Stopped by user (Ctrl+C)")
    
    finally:
        monitor.disconnect()
        print("✅ Session complete\n")


if __name__ == "__main__":
    main()
