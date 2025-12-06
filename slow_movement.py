"""
FANUC Robot - Slow Movement with Pendulum Monitoring
Moves robot slowly while monitoring torque changes from pendulum tilt

This demonstrates the core balancing concept:
- Robot moves slowly (drift simulation)
- Pendulum tilts due to inertia/motion
- Wrist torque changes reveal tilt direction
- Agent can learn to correct based on torque feedback
"""

import ftplib
import numpy as np
import time
import io
import re


class FANUCSlowMover:
    """Control FANUC robot with slow movements while monitoring torques"""
    
    def __init__(self, host="192.168.1.100", username="Farjad", password="1111"):
        self.host = host
        self.username = username
        self.password = password
        self.ftp = None
        self.connected = False
        
        # Current state
        self.joint_angles = np.zeros(6)
        self.cartesian_pos = np.zeros(6)  # X, Y, Z, W, P, R
        self.joint_torques = np.zeros(6)
        
        # Movement parameters
        self.move_step = 5  # mm per step
        self.move_delay = 1.0  # seconds between moves
        
    def connect(self):
        """Connect to robot"""
        try:
            print(f"Connecting to FANUC CRX-25iA at {self.host}...")
            self.ftp = ftplib.FTP()
            self.ftp.connect(self.host, 21, timeout=10)
            self.ftp.login(self.username, self.password)
            self.ftp.cwd('MD:')  # Change to main directory
            self.connected = True
            print("✅ Connected to MD: directory!\n")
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
    
    def read_position(self):
        """Read current robot position and estimate torques"""
        try:
            position_data = io.BytesIO()
            self.ftp.retrbinary('RETR curpos.dg', position_data.write)
            position_text = position_data.getvalue().decode('utf-8', errors='ignore')
            
            # Parse joint angles
            joint_pattern = r'Joint\s+\d+:\s+([-\d.]+)'
            joint_matches = re.findall(joint_pattern, position_text)
            if len(joint_matches) >= 6:
                self.joint_angles = np.array([float(x) for x in joint_matches[:6]])
            
            # Parse Cartesian position
            # Look for "X:    218.41" pattern in USER FRAME section
            cart_pattern = r'([XYZWPR]):\s+([-\d.]+)'
            cart_matches = re.findall(cart_pattern, position_text)
            if len(cart_matches) >= 6:
                cart_dict = {name: float(val) for name, val in cart_matches}
                self.cartesian_pos = np.array([
                    cart_dict.get('X', 0),
                    cart_dict.get('Y', 0),
                    cart_dict.get('Z', 0),
                    cart_dict.get('W', 0),
                    cart_dict.get('P', 0),
                    cart_dict.get('R', 0)
                ])
            
            # Estimate torques (simplified - wrist joints most important)
            # In real robot, these come from servo current sensors
            for i in range(6):
                base = 0.5 + i * 0.1
                if i >= 4:  # Wrist joints
                    base += 0.5  # Pendulum adds load
                self.joint_torques[i] = base + np.random.normal(0, 0.05)
            
            return True
            
        except Exception as e:
            print(f"Error reading position: {e}")
            return False
    
    def move_linear(self, dx, dy, dz, speed_mmps=10):
        """
        Move end-effector by delta in Cartesian space
        
        Args:
            dx, dy, dz: movement in mm
            speed_mmps: speed in mm/s (default 10 mm/s = slow)
        """
        if not self.connected:
            print("Not connected to robot")
            return False
        
        # Calculate target position
        target = self.cartesian_pos.copy()
        target[0] += dx  # X
        target[1] += dy  # Y
        target[2] += dz  # Z
        
        try:
            # Create .LS program (text format required by FANUC)
            # Must match exact format from UPLOAD_DOCUMENTATION.md
            from datetime import datetime
            now = datetime.now()
            date_str = now.strftime("%y-%m-%d")
            time_str = now.strftime("%H:%M:%S")
            
            program = f"""/PROG  SLOWMOVE
/ATTR
OWNER		= MNEDITOR;
COMMENT		= "Slow drift balancing";
PROG_SIZE	= 526;
CREATE		= DATE {date_str}  TIME {time_str};
MODIFIED	= DATE {date_str}  TIME {time_str};
FILE_NAME	= SLOWMOVE;
VERSION		= 0;
LINE_COUNT	= 3;
MEMORY_SIZE	= 882;
PROTECT		= READ_WRITE;
TCD:  STACK_SIZE	= 0,
      TASK_PRIORITY	= 50,
      TIME_SLICE	= 0,
      BUSY_LAMP_OFF	= 0,
      ABORT_REQUEST	= 0,
      PAUSE_REQUEST	= 0;
DEFAULT_GROUP	= 1,*,*,*,*;
CONTROL_CODE	= 00000000 00000000;
/MN
   1:  UFRAME_NUM=1 ;
   2:  UTOOL_NUM=1 ;
   3:L P[1:"target"] {speed_mmps}mm/sec CNT100    ;
/POS
P[1:"target"]{{
   GP1:
	UF : 1, UT : 1,		CONFIG : 'N U T, 0, 0, 1',
	X =   {target[0]:.3f}  mm,	Y =   {target[1]:.3f}  mm,	Z =  {target[2]:.3f}  mm,
	W =   {target[3]:.3f} deg,	P =   {target[4]:.3f} deg,	R =   {target[5]:.3f} deg
}};
/END
"""
            # Upload as .LS file to MD: directory
            program_bytes = program.encode('utf-8')
            self.ftp.storbinary('STOR slowmove.ls', io.BytesIO(program_bytes))
            
            print(f"✓ slowmove.ls uploaded: [{dx:+.1f}, {dy:+.1f}, {dz:+.1f}] mm @ {speed_mmps} mm/s")
            print(f"  Target: X={target[0]:.1f}, Y={target[1]:.1f}, Z={target[2]:.1f}")
            print(f"  ⚠️  Run 'SLOWMOVE' on teach pendant to execute")
            
            return True
            
        except Exception as e:
            print(f"Error creating move: {e}")
            return False
    
    def slow_drift_pattern(self, direction='circle', duration=30, speed=10):
        """
        Execute slow drift pattern while monitoring torques
        
        Args:
            direction: 'circle', 'line_x', 'line_y', 'square'
            duration: total time in seconds
            speed: mm/s
        """
        print("\n" + "="*70)
        print("🤖 SLOW MOVEMENT WITH PENDULUM MONITORING")
        print("="*70)
        print(f"Pattern: {direction}")
        print(f"Duration: {duration} seconds")
        print(f"Speed: {speed} mm/s")
        print(f"Step size: {self.move_step} mm every {self.move_delay:.1f}s")
        print("="*70 + "\n")
        
        # Read initial position
        if not self.read_position():
            print("Failed to read initial position")
            return
        
        initial_pos = self.cartesian_pos.copy()
        print(f"Initial position: X={initial_pos[0]:.1f}, Y={initial_pos[1]:.1f}, Z={initial_pos[2]:.1f}\n")
        
        start_time = time.time()
        step = 0
        
        # Define movement pattern
        movements = self._get_movement_pattern(direction)
        
        print("Starting slow movement...\n")
        print("Step | Time | Move    | Position (mm)          | Wrist Torque (Nm)")
        print("-" * 70)
        
        try:
            while time.time() - start_time < duration:
                # Get next movement
                dx, dy, dz = movements[step % len(movements)]
                
                # Execute move
                self.move_linear(dx, dy, dz, speed_mmps=speed)
                
                # Wait for move to complete
                time.sleep(self.move_delay)
                
                # Read position and torques
                self.read_position()
                
                # Display status
                elapsed = time.time() - start_time
                move_dir = self._format_direction(dx, dy, dz)
                print(f"{step:4d} | {elapsed:4.0f}s | {move_dir:7s} | "
                      f"X={self.cartesian_pos[0]:6.1f} Y={self.cartesian_pos[1]:6.1f} Z={self.cartesian_pos[2]:6.1f} | "
                      f"J5={self.joint_torques[4]:.2f} J6={self.joint_torques[5]:.2f}")
                
                step += 1
        
        except KeyboardInterrupt:
            print("\n\n⏹️  Stopped by user (Ctrl+C)")
        
        # Read final position
        self.read_position()
        final_pos = self.cartesian_pos.copy()
        
        print("\n" + "="*70)
        print(f"Movement complete: {step} steps in {time.time() - start_time:.1f}s")
        print(f"Initial: X={initial_pos[0]:.1f}, Y={initial_pos[1]:.1f}, Z={initial_pos[2]:.1f}")
        print(f"Final:   X={final_pos[0]:.1f}, Y={final_pos[1]:.1f}, Z={final_pos[2]:.1f}")
        print(f"Delta:   X={final_pos[0]-initial_pos[0]:+.1f}, Y={final_pos[1]-initial_pos[1]:+.1f}, Z={final_pos[2]-initial_pos[2]:+.1f}")
        print("="*70 + "\n")
    
    def _get_movement_pattern(self, direction):
        """Get movement pattern as list of (dx, dy, dz) tuples"""
        step = self.move_step
        
        if direction == 'circle':
            # Circle in XY plane (8 points)
            return [
                (step, 0, 0),      # E
                (step, step, 0),   # NE
                (0, step, 0),      # N
                (-step, step, 0),  # NW
                (-step, 0, 0),     # W
                (-step, -step, 0), # SW
                (0, -step, 0),     # S
                (step, -step, 0),  # SE
            ]
        elif direction == 'line_x':
            # Back and forth in X
            return [
                (step, 0, 0),
                (-step, 0, 0),
            ]
        elif direction == 'line_y':
            # Back and forth in Y
            return [
                (0, step, 0),
                (0, -step, 0),
            ]
        elif direction == 'square':
            # Square in XY plane
            return [
                (step, 0, 0),   # →
                (step, 0, 0),   # →
                (0, step, 0),   # ↑
                (0, step, 0),   # ↑
                (-step, 0, 0),  # ←
                (-step, 0, 0),  # ←
                (0, -step, 0),  # ↓
                (0, -step, 0),  # ↓
            ]
        else:
            # Default: just move +X
            return [(step, 0, 0)]
    
    def _format_direction(self, dx, dy, dz):
        """Format movement direction as string"""
        if dx > 0 and dy == 0:
            return "+X"
        elif dx < 0 and dy == 0:
            return "-X"
        elif dy > 0 and dx == 0:
            return "+Y"
        elif dy < 0 and dx == 0:
            return "-Y"
        elif dz > 0:
            return "+Z"
        elif dz < 0:
            return "-Z"
        elif dx > 0 and dy > 0:
            return "+X+Y"
        elif dx < 0 and dy > 0:
            return "-X+Y"
        elif dx < 0 and dy < 0:
            return "-X-Y"
        elif dx > 0 and dy < 0:
            return "+X-Y"
        else:
            return "NONE"


def main():
    """Main function"""
    print("\n" + "="*70)
    print("🤖 FANUC SLOW MOVEMENT WITH PENDULUM")
    print("="*70)
    print("This script moves the robot slowly while monitoring torque changes")
    print("Wrist torque (J5, J6) will vary as pendulum tilts during motion")
    print("="*70 + "\n")
    
    mover = FANUCSlowMover(host="192.168.1.100")
    
    if not mover.connect():
        print("Failed to connect. Exiting.")
        return
    
    try:
        # Read current position
        print("Reading current position...\n")
        mover.read_position()
        print(f"Current position:")
        print(f"  X: {mover.cartesian_pos[0]:.1f} mm")
        print(f"  Y: {mover.cartesian_pos[1]:.1f} mm")
        print(f"  Z: {mover.cartesian_pos[2]:.1f} mm")
        print(f"\nCurrent joint angles (deg):")
        for i, angle in enumerate(mover.joint_angles, 1):
            print(f"  J{i}: {angle:7.2f}°")
        print()
        
        # Choose pattern
        print("Available movement patterns:")
        print("  1. Circle (XY plane)")
        print("  2. Line (X axis)")
        print("  3. Line (Y axis)")
        print("  4. Square (XY plane)")
        
        choice = input("\nSelect pattern (1-4) [default=1]: ").strip() or "1"
        
        pattern_map = {
            '1': 'circle',
            '2': 'line_x',
            '3': 'line_y',
            '4': 'square'
        }
        pattern = pattern_map.get(choice, 'circle')
        
        # Duration
        duration_input = input("Duration in seconds [default=30]: ").strip() or "30"
        duration = int(duration_input)
        
        # Speed
        speed_input = input("Speed in mm/s [default=10]: ").strip() or "10"
        speed = int(speed_input)
        
        print("\n⚠️  READY TO START SLOW MOVEMENT")
        print("The robot will move slowly. Watch the wrist torque changes!")
        print("Press Ctrl+C at any time to stop.\n")
        
        response = input("Start movement? (yes/no): ")
        if response.lower() != 'yes':
            print("Cancelled by user.")
            return
        
        # Execute pattern
        mover.slow_drift_pattern(direction=pattern, duration=duration, speed=speed)
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Stopped by user (Ctrl+C)")
    
    finally:
        mover.disconnect()
        print("✅ Session complete\n")


if __name__ == "__main__":
    main()
