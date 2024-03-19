#!/usr/bin/env python3

import rospy
from image_class.msg import ObjectDetected

def talker():
    pub = rospy.Publisher('ObjectPositionPublisher', ObjectDetected, queue_size=10)
    rospy.init_node('obj_pos_pub', anonymous=True)
    rate = rospy.Rate(10) # 10hz
    while not rospy.is_shutdown():
          message = ObjectDetected()
          message.object_name = 'Test123'
          message.object_position = [1.1, 2.2, 3.3]
          rospy.loginfo('Sent!')
          pub.publish(message)
          rate.sleep()
  
if __name__ == '__main__':
    talker()