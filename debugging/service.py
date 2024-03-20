#!/usr/bin/env python3

from __future__ import print_function

from image_class.srv import Connection
import rospy

def connection_response(req):
    print(f'Request Achieved from {req.IP}!')
    resp = Connection._response_class()
    resp.status = True
    return resp



def check_connection():
    rospy.init_node('NodeConCheck')
    s = rospy.Service('CheckConnection', Connection, connection_response)
    print("Service Started!")
    rospy.spin()

if __name__ == "__main__":
    check_connection()