#!/usr/bin/env python3

import math

import serial
from serial import SerialException

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32
from geometry_msgs.msg import Quaternion


class SerialSensorNode(Node):
    """Read Arduino serial data and publish steer angle, speed, and IMU topics."""

    def __init__(self):
        super().__init__('serial_sensor_node')

        self.declare_parameter('serial_port', '/dev/ttyUSB0')
        self.declare_parameter('baud_rate', 115200)
        self.declare_parameter('read_rate', 50.0)
        self.declare_parameter('imu_frame_id', 'imu_link')

        self.serial_port = self.get_parameter('serial_port').value
        self.baud_rate = self.get_parameter('baud_rate').value
        self.read_rate = self.get_parameter('read_rate').value
        self.imu_frame_id = self.get_parameter('imu_frame_id').value

        self.steer_pub = self.create_publisher(Float32, '/steer_angle', 10)
        self.speed_pub = self.create_publisher(Float32, '/speed', 10)
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 10)

        self.serial_conn = None
        self.connect_serial()

        self.create_timer(1.0 / self.read_rate, self.read_serial_data)
        self.get_logger().info(f'Serial sensor node started on {self.serial_port}')

    def connect_serial(self) -> None:
        """Open the serial port and recover from disconnects."""
        if self.serial_conn is not None:
            try:
                self.serial_conn.close()
            except SerialException:
                pass

        try:
            self.serial_conn = serial.Serial(
                port=self.serial_port,
                baudrate=self.baud_rate,
                timeout=1.0,
            )
            self.serial_conn.reset_input_buffer()
            self.get_logger().info(f'Connected to serial port {self.serial_port}')
        except SerialException as exc:
            self.serial_conn = None
            self.get_logger().error(f'Unable to open serial port {self.serial_port}: {exc}')

    def read_serial_data(self) -> None:
        """Read one line from Arduino and publish topics when valid data arrives."""
        if self.serial_conn is None or not self.serial_conn.is_open:
            self.connect_serial()
            return

        try:
            raw_line = self.serial_conn.readline()
            if not raw_line:
                return

            line = raw_line.decode('utf-8', errors='ignore').strip()
            if line:
                self.parse_and_publish(line)
        except SerialException as exc:
            self.get_logger().error(f'Serial read error: {exc}')
            self.serial_conn = None
        except Exception as exc:
            self.get_logger().warn(f'Unexpected data error: {exc}')

    def parse_and_publish(self, data_str: str) -> None:
        """Parse Arduino CSV payload and publish ROS2 topics."""
        parts = data_str.split(',')
        if len(parts) != 6:
            self.get_logger().warn(f'Invalid data format: {data_str}')
            return

        try:
            steer_angle = float(parts[0])
            speed = float(parts[1])
            yaw_deg = float(parts[2])
            gyro_z = float(parts[3])
            acc_x = float(parts[4])
            acc_y = float(parts[5])
        except ValueError as exc:
            self.get_logger().warn(f'Parse error: {exc}')
            return

        now = self.get_clock().now()

        steer_msg = Float32()
        steer_msg.data = steer_angle
        self.steer_pub.publish(steer_msg)

        speed_msg = Float32()
        speed_msg.data = speed
        self.speed_pub.publish(speed_msg)

        imu_msg = Imu()
        imu_msg.header.stamp = now.to_msg()
        imu_msg.header.frame_id = self.imu_frame_id

        yaw_rad = math.radians(yaw_deg)
        imu_msg.orientation = self._yaw_to_quaternion(yaw_rad)

        imu_msg.angular_velocity.x = 0.0
        imu_msg.angular_velocity.y = 0.0
        imu_msg.angular_velocity.z = gyro_z

        imu_msg.linear_acceleration.x = acc_x
        imu_msg.linear_acceleration.y = acc_y
        imu_msg.linear_acceleration.z = 0.0

        imu_msg.orientation_covariance = [0.1, 0.0, 0.0,
                                          0.0, 0.1, 0.0,
                                          0.0, 0.0, 0.2]
        imu_msg.angular_velocity_covariance = [0.02, 0.0, 0.0,
                                               0.0, 0.02, 0.0,
                                               0.0, 0.0, 0.05]
        imu_msg.linear_acceleration_covariance = [0.05, 0.0, 0.0,
                                                 0.0, 0.05, 0.0,
                                                 0.0, 0.0, 0.1]

        self.imu_pub.publish(imu_msg)

    @staticmethod
    def _yaw_to_quaternion(yaw: float) -> Quaternion:
        q = Quaternion()
        q.x = 0.0
        q.y = 0.0
        q.z = math.sin(yaw / 2.0)
        q.w = math.cos(yaw / 2.0)
        return q


def main(args=None):
    rclpy.init(args=args)
    node = SerialSensorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
