#!/usr/bin/env python3

from __future__ import print_function

import rospy
from image_class.srv import Connection

def connection_client():
    rospy.wait_for_service('CheckConnection')
    print('Service Found!')
    try:
        connection_service = rospy.ServiceProxy('CheckConnection', Connection)
        req = Connection._request_class()
        req.IP = 'IP'
        resp = connection_service(req)
        print('Acquired a Return!')
        return resp.status
    except rospy.ServiceException as e:
        print("Service call failed: %s"%e)

if __name__ == "__main__":
    rospy.init_node('NodeConCheck2')
    resp = connection_client()
    print(resp)
    rospy.spin()